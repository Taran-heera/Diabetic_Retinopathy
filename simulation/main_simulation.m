function results = main_simulation(parameters, modelMetrics)
%MAIN_SIMULATION Stochastic discrete-event model of an AI-assisted DR screening pathway.
%   results = main_simulation()                     % all defaults
%   results = main_simulation(parameters)           % override any field
%   results = main_simulation(parameters, rates)    % rates from load_model_rates()
%
%   Same contract as backend/app/simulation.py (_simulate) so MATLAB and Python
%   can be cross-validated (see cross_validate.m). Called by the web API through
%   the MATLAB Engine for Python. Runs in base MATLAB (no toolboxes) and in
%   GNU Octave 7+.
%
%   Pathway:
%     Poisson arrivals -> camera capture (c servers, recapture loop, max 3 tries)
%       -> AI grading -> triage
%            urgent  : 2 reads, top priority
%            flagged : 1 read, or 2 when the AI is uncertain (dualReadRate)
%            routine : human read only for an audit sample (auditRate)
%     Without AI every patient needs one human read (FIFO).
%   Service times are lognormal with mean m and coefficient of variation serviceCV.
%
%   Example:
%     r = main_simulation(struct('patientsPerHour', 20, 'specialists', 2));
%     r = main_simulation(struct(), load_model_rates());   % use the trained model's rates
if nargin < 1 || isempty(parameters), parameters = struct(); end
if nargin < 2 || isempty(modelMetrics), modelMetrics = struct(); end
p = applyDefaults(parameters);
rateFields = {'referralRate', 'urgentRate', 'dualReadRate'};
for k = 1:numel(rateFields)
    if isfield(modelMetrics, rateFields{k}), p.(rateFields{k}) = modelMetrics.(rateFields{k}); end
end
p.cameras = round(p.cameras); p.specialists = round(p.specialists);
validate(p);
if exist('OCTAVE_VERSION', 'builtin')
    rand('twister', p.seed); randn('state', p.seed); %#ok<RAND>
else
    rng(p.seed, 'twister');
end

horizon = p.hours * 3600;
% ---- Poisson arrivals ---------------------------------------------------
arrival = zeros(0, 1);
t = 0;
while true
    t = t + exprnd_(3600 / p.patientsPerHour);
    if t > horizon, break; end
    arrival(end+1, 1) = t; %#ok<AGROW>
end
if isempty(arrival), arrival = 0; end
n = numel(arrival);

URGENT = 1; FLAGGED = 2; ROUTINE = 3;
cameraFree = zeros(p.cameras, 1);
cameraBusy = 0;
ready = zeros(n, 1); attempts = zeros(n, 1); reads = zeros(n, 1);
priority = zeros(n, 1); category = zeros(n, 1);
for i = 1:n
    r = arrival(i);
    while true
        [freeAt, k] = min(cameraFree);
        startT = max(freeAt, r);
        d = lognrnd_(p.captureSeconds, p.serviceCV);
        cameraFree(k) = startT + d;
        cameraBusy = cameraBusy + d;
        r = cameraFree(k);
        attempts(i) = attempts(i) + 1;
        if attempts(i) >= 3 || rand() >= p.recaptureRate, break; end
    end
    u = rand();
    if p.aiEnabled
        r = r + p.aiSeconds + p.networkSeconds;
        if u < p.urgentRate
            category(i) = URGENT;  reads(i) = 2; priority(i) = 0;
        elseif u < p.referralRate
            category(i) = FLAGGED; priority(i) = 1;
            reads(i) = 1 + (rand() < p.dualReadRate);
        else
            category(i) = ROUTINE; priority(i) = 2;
            reads(i) = double(rand() < p.auditRate);
        end
    else
        if u < p.urgentRate, category(i) = URGENT;
        elseif u < p.referralRate, category(i) = FLAGGED;
        else, category(i) = ROUTINE; end
        reads(i) = 1; priority(i) = 1;
    end
    ready(i) = r;
end

% ---- grader pool: non-preemptive priority queue -------------------------
jobPatient = repelem((1:n)', reads);
jobs = sortrows([ready(jobPatient), priority(jobPatient), jobPatient], [1 2 3]);
graderFree = zeros(p.specialists, 1);
graderBusy = 0;
done = ready; wait = zeros(n, 1);
pending = zeros(0, 3);   % [priority, readyTime, patient]
j = 1; clock = 0; nJobs = size(jobs, 1);
while j <= nJobs || ~isempty(pending)
    [freeAt, k] = min(graderFree);
    clock = max(clock, freeAt);
    while j <= nJobs && jobs(j, 1) <= clock
        pending(end+1, :) = [jobs(j, 2), jobs(j, 1), jobs(j, 3)]; %#ok<AGROW>
        j = j + 1;
    end
    if isempty(pending)
        clock = jobs(j, 1);
        continue
    end
    pending = sortrows(pending, [1 2 3]);
    job = pending(1, :); pending(1, :) = [];
    i = job(3);
    startT = max(clock, job(2));
    d = lognrnd_(p.specialistSeconds, p.serviceCV);
    graderFree(k) = startT + d;
    graderBusy = graderBusy + d;
    wait(i) = max(wait(i), startT - job(2));
    done(i) = max(done(i), graderFree(k));
end

endT = max(done);
span = max(horizon, endT);
turnaround = sort(done - arrival);
camU = min(1, cameraBusy / (p.cameras * span));
grdU = min(1, graderBusy / (p.specialists * span));
if grdU > camU + 0.08, bottleneck = 'Graders';
elseif camU > grdU + 0.08, bottleneck = 'Cameras';
else, bottleneck = 'Balanced'; end

% Flat struct of scalars/char only, so the MATLAB Engine converts it cleanly.
results = struct( ...
    'patients', n, ...
    'averageCompletionSeconds', mean(turnaround), ...
    'p90CompletionSeconds', turnaround(floor(0.9 * (n - 1)) + 1), ...
    'averageSpecialistWaitSeconds', meanOrZero(wait(reads > 0)), ...
    'urgentWaitSeconds', meanOrZero(wait(category == URGENT)), ...
    'throughputPerHour', n / (span / 3600), ...
    'humanReads', sum(reads), ...
    'readsPerPatient', sum(reads) / n, ...
    'urgentPatients', sum(category == URGENT), ...
    'flaggedPatients', sum(category == FLAGGED), ...
    'routinePatients', sum(category == ROUTINE), ...
    'recaptures', sum(attempts - 1), ...
    'cameraUtilization', camU, ...
    'specialistUtilization', grdU, ...
    'overrunMinutes', max(0, endT - horizon) / 60, ...
    'bottleneck', bottleneck, ...
    'referralRate', p.referralRate, ...
    'urgentRate', p.urgentRate, ...
    'dualReadRate', p.dualReadRate, ...
    'aiEnabled', logical(p.aiEnabled), ...
    'seed', p.seed, ...
    'implementation', 'MATLAB stochastic DES (main_simulation.m)');
end

% ------------------------------------------------------------------------
function p = applyDefaults(p)
d = default_parameters();
names = fieldnames(d);
for k = 1:numel(names)
    if ~isfield(p, names{k}), p.(names{k}) = d.(names{k}); end
end
end

function validate(p)
assert(p.patientsPerHour > 0, 'patientsPerHour must be > 0');
assert(p.hours > 0, 'hours must be > 0');
assert(p.cameras >= 1 && p.specialists >= 1, 'need at least one camera and one specialist');
rates = {'referralRate', 'urgentRate', 'recaptureRate', 'dualReadRate', 'auditRate'};
for k = 1:numel(rates)
    v = p.(rates{k});
    assert(v >= 0 && v <= 1, '%s must be in [0, 1]', rates{k});
end
assert(p.urgentRate <= p.referralRate, 'urgentRate must not exceed referralRate');
end

function x = exprnd_(mu)
% Toolbox-free exponential sample with mean mu.
x = -mu * log(rand());
end

function x = lognrnd_(m, cv)
% Toolbox-free lognormal sample with mean m and coefficient of variation cv.
if cv <= 0 || m <= 0, x = m; return; end
s2 = log(1 + cv^2);
x = exp(log(m) - s2 / 2 + sqrt(s2) * randn());
end

function m = meanOrZero(v)
if isempty(v), m = 0; else, m = mean(v); end
end
