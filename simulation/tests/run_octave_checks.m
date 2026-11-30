%RUN_OCTAVE_CHECKS Checks for main_simulation that run in GNU Octave (no MATLAB needed).
%   octave-cli --eval "run('simulation/tests/run_octave_checks.m')"
%   Mirrors test_main_simulation.m and cross_validate.m without matlab.unittest
%   or tables. Exits with status 1 if any check fails.
simDir = fileparts(fileparts(mfilename('fullpath')));
addpath(simDir);
nFail = 0;
function m = avgKpi(params, field, n)
  v = zeros(n, 1);
  for s = 1:n
    params.seed = s;
    r = main_simulation(params);
    v(s) = r.(field);
  end
  m = mean(v);
end
function out = ifelse_(c, a, b)
  if c, out = a; else, out = b; end
end
function nFail = check(nFail, name, ok)
  if ok, printf('  PASS  %s\n', name); else, printf('  FAIL  %s\n', name); nFail = nFail + 1; end
end

printf('\n=== Unit checks ===\n');
a = main_simulation(struct('seed', 7)); b = main_simulation(struct('seed', 7));
nFail = check(nFail, 'same seed is reproducible', isequal(a, b));
c = main_simulation(struct('seed', 8));
nFail = check(nFail, 'different seeds differ', a.averageCompletionSeconds ~= c.averageCompletionSeconds);
r = main_simulation(struct());
nFail = check(nFail, 'outputs are sane', r.patients > 0 && r.cameraUtilization <= 1 && ...
  r.specialistUtilization <= 1 && r.urgentPatients + r.flaggedPatients + r.routinePatients == r.patients ...
  && ischar(r.bottleneck));
r = main_simulation(struct('aiEnabled', false));
nFail = check(nFail, 'without AI every patient is read', r.humanReads == r.patients && r.readsPerPatient == 1);
nFail = check(nFail, 'AI reduces human reads', ...
  avgKpi(struct(), 'humanReads', 30) < avgKpi(struct('aiEnabled', false), 'humanReads', 30));
nFail = check(nFail, 'more graders cut waits', ...
  avgKpi(struct('patientsPerHour', 20, 'aiEnabled', false, 'specialists', 3), 'averageSpecialistWaitSeconds', 30) < ...
  avgKpi(struct('patientsPerHour', 20, 'aiEnabled', false), 'averageSpecialistWaitSeconds', 30));
r = main_simulation(struct('recaptureRate', 0));
nFail = check(nFail, 'no recaptures at rate 0', r.recaptures == 0);
p = struct('patientsPerHour', 20, 'urgentRate', 0.1, 'referralRate', 0.4);
nFail = check(nFail, 'urgent patients wait less', ...
  avgKpi(p, 'urgentWaitSeconds', 30) < avgKpi(p, 'averageSpecialistWaitSeconds', 30));
rates = load_model_rates();
r = main_simulation(struct(), rates);
nFail = check(nFail, sprintf('model rates load (referral %.3f, urgent %.3f, dual %.3f)', ...
  rates.referralRate, rates.urgentRate, rates.dualReadRate), ...
  rates.urgentRate <= rates.referralRate && r.referralRate == rates.referralRate);
threw = false; try, main_simulation(struct('referralRate', 1.5)); catch, threw = true; end
threw2 = false; try, main_simulation(struct('urgentRate', 0.5, 'referralRate', 0.2)); catch, threw2 = true; end
nFail = check(nFail, 'invalid rates rejected', threw && threw2);

printf('\n=== Cross-validation against Python (200 seeds) ===\n');
ref = jsondecode(fileread(fullfile(simDir, 'reference', 'python_reference.json')));
names = fieldnames(ref.scenarios);
printf('  %-22s %-30s %10s %10s %7s %6s\n', 'scenario', 'metric', 'python', 'octave', 'diff%', 'z');
for s = 1:numel(names)
  sc = ref.scenarios.(names{s});
  params = sc.parameters;
  vals = zeros(ref.seeds, numel(ref.metrics));
  for seed = 1:ref.seeds
    params.seed = seed;
    out = main_simulation(params);
    for m = 1:numel(ref.metrics), vals(seed, m) = out.(ref.metrics{m}); end
  end
  for m = 1:numel(ref.metrics)
    k = ref.metrics{m};
    mo = mean(vals(:, m)); so = std(vals(:, m));
    mp = sc.mean.(k); sp = sc.std.(k);
    z = (mo - mp) / max(sqrt(so^2 / ref.seeds + sp^2 / ref.seeds), eps);
    rel = abs(mo - mp) / max(abs(mp), eps);
    ok = abs(z) < 4 || rel < 0.03;
    if ~ok, nFail = nFail + 1; end
    printf('  %-22s %-30s %10.3f %10.3f %6.1f%% %6.2f %s\n', names{s}, k, mp, mo, 100 * rel, z, ...
      ifelse_(ok, '', '<-- FAIL'));
  end
end

if nFail == 0
  printf('\nALL CHECKS PASSED\n');
else
  printf('\n%d CHECK(S) FAILED\n', nFail);
  exit(1);
end
