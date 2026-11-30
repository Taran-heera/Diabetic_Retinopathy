function report = cross_validate(nSeeds)
%CROSS_VALIDATE Check that MATLAB main_simulation matches the Python simulator.
%   report = cross_validate()      % 200 seeds per scenario
%   report = cross_validate(50)    % quicker
%
%   Reads simulation/reference/python_reference.json (written by
%   scripts/sim_reference.py), runs the same scenarios in MATLAB and compares
%   the mean of every KPI with a two-sample z-test. A KPI passes when
%   |z| < 4 or the relative difference is under 3%. Both languages use their
%   own random generators, so only the distributions are expected to agree.
if nargin < 1, nSeeds = 200; end
here = fileparts(mfilename('fullpath'));
refPath = fullfile(here, 'reference', 'python_reference.json');
assert(isfile(refPath), 'Missing %s - run scripts\\sim_reference.py first.', refPath);
ref = jsondecode(fileread(refPath));
metrics = ref.metrics;
scenarios = fieldnames(ref.scenarios);

rows = {};
allPass = true;
for s = 1:numel(scenarios)
    sc = ref.scenarios.(scenarios{s});
    params = sc.parameters;
    if isempty(params), params = struct(); end
    values = zeros(nSeeds, numel(metrics));
    for seed = 1:nSeeds
        params.seed = seed;
        r = main_simulation(params);
        for m = 1:numel(metrics), values(seed, m) = r.(metrics{m}); end
    end
    for m = 1:numel(metrics)
        mMat = mean(values(:, m)); sMat = std(values(:, m));
        mPy = sc.mean.(metrics{m}); sPy = sc.std.(metrics{m});
        se = sqrt(sMat^2 / nSeeds + sPy^2 / ref.seeds);
        z = (mMat - mPy) / max(se, eps);
        rel = abs(mMat - mPy) / max(abs(mPy), eps);
        pass = abs(z) < 4 || rel < 0.03;
        allPass = allPass && pass;
        rows(end+1, :) = {scenarios{s}, metrics{m}, mPy, mMat, 100 * rel, z, pass}; %#ok<AGROW>
    end
end
report = cell2table(rows, 'VariableNames', ...
    {'Scenario', 'Metric', 'PythonMean', 'MatlabMean', 'RelDiffPct', 'Z', 'Pass'});
disp(report);
if allPass
    fprintf('\nPASS: MATLAB and Python simulators agree on all %d checks.\n', height(report));
else
    fprintf(2, '\nFAIL: %d of %d checks differ - see rows with Pass = false.\n', ...
        sum(~report.Pass), height(report));
end
end
