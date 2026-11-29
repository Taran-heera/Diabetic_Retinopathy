function results = main_simulation(parameters, modelMetrics)
%MAIN_SIMULATION Stochastic discrete-event model of an AI-assisted DR screening pathway.
%   results = main_simulation(parameters)
%   results = main_simulation(parameters, modelMetrics)
%
%   Same contract as backend/app/simulation.py so MATLAB and Python can be
%   cross-validated. Called natively by the web API via the MATLAB Engine API.
%
%   Pathway:
%     Poisson arrivals -> camera capture (c servers, recapture loop)
%       -> AI grading -> triage
%            urgent  : 2 reads, priority queue
%            flagged : 1 read, or 2 when the AI is uncertain (dualReadRate)
%            routine : audit sample only (auditRate)
%     Without AI every patient needs one human read (FIFO).
%   Service times are lognormal with coefficient of variation serviceCV.
%
%   Example:
%     r = main_simulation(struct('patientsPerHour', 20, 'specialists', 2)); disp(r)
%     (any omitted field takes the default listed in defaultParameters below)
arguments
    parameters struct
    modelMetrics struct = struct()
end
p = applyDefaults(parameters);
if isfield(modelMetrics, 'referralRate'), p.referralRate = modelMetrics.referralRate; end
rng(p.seed, 'twister');

horizon = p.hours * 3600;
% ---- Poisson arrivals ---------------------------------------------------
arrival = [];
t = 0;
while true
    t = t + exprnd_(3600 / p.patientsPerHour);
    if t > horizon, break; end
    arrival(end+1, 1) = t; %#ok<AGROW>
end
if isempty(arrival), arrival = 0; end
n = numel(arrival);

cameraFree = zeros(p.cameras, 1);
cameraBusy = 0;
ready = zeros(n, 1); attempts = zeros(n, 1); reads = zeros(n, 1);
priority = zeros(n, 1); category = strings(n, 1);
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
            category(i) = "urgent";  reads(i) = 2; priority(i) = 0;
        elseif u < p.referralRate
            category(i) = "flagged"; priority(i) = 1;
            reads(i) = 1 + (rand() < p.dualReadRate);
        else
            category(i) = "routine"; priority(i) = 2;
            reads(i) = double(rand() < p.auditRate);
        end
    else
        if u < p.urgentRate, category(i) = "urgent";
        elseif u < p.referralRate, category(i) = "flagged";
        else, category(i) = "routine"; end
        reads(i) = 1; priority(i) = 1;
    end
    ready(i) = r;
end

% ---- grader pool: non-preemptive priority queue -------------------------
jobPatient = repelem((1:n)', reads);
jobs = sortrows([ready(jobPatient), priority(jobPatient), jobPatient], [1 2]);
graderFree = zeros(p.specialists, 1);
graderBusy = 0;
done = ready; wait = zeros(n, 1);
pending = zeros(0, 3);   % [priority, readyTime, patient]
j = 1; clock = 0;
while j <= size(jobs, 1) || ~isempty(pending)
    [freeAt, k] = min(graderFree);
    clock = max(clock, freeAt);
    while j <= size(jobs, 1) && jobs(j, 1) <= clock
        pending(end+1, :) = [jobs(j, 2), jobs(j, 1), jobs(j, 3)]; %#ok<AGROW>
        j = j + 1;
    end
    if isempty(pending)
        clock = jobs(j, 1);
        continue
    end
    pending = sortrows(pending, [1 2]);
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
if grdU > camU + 0.08, bottleneck = "Graders";
elseif camU > grdU + 0.08, bottleneck = "Cameras";
else, bottleneck = "Balanced"; end
urgent = category == "urgent";

results = struct( ...
    'patients', n, ...
    'averageCompletionSeconds', mean(turnaround), ...
    'p90CompletionSeconds', turnaround(max(1, floor(0.9 * (n - 1)) + 1)), ...
    'averageSpecialistWaitSeconds', mean(wait(reads > 0)), ...
    'urgentWaitSeconds', meanOrZero(wait(urgent)), ...
    'throughputPerHour', n / (span / 3600), ...
    'humanReads', sum(reads), ...
    'readsPerPatient', sum(reads) / n, ...
    'recaptures', sum(attempts - 1), ...
    'cameraUtilization', camU, ...
    'specialistUtilization', grdU, ...
    'overrunMinutes', max(0, endT - horizon) / 60, ...
    'bottleneck', bottleneck, ...
    'referralRate', p.referralRate, ...
    'seed', p.seed, ...
    'implementation', "MATLAB stochastic DES (main_simulation.m)");
end

% ------------------------------------------------------------------------
function p = applyDefaults(p)
d = defaultParameters();
names = fieldnames(d);
for k = 1:numel(names)
    if ~isfield(p, names{k}), p.(names{k}) = d.(names{k}); end
end
end

function d = defaultParameters()
d = struct('patientsPerHour', 12, 'hours', 8, 'cameras', 2, 'specialists', 1, ...
    'captureSeconds', 120, 'aiEnabled', true, 'aiSeconds', 4, 'specialistSeconds', 240, ...
    'networkSeconds', 2, 'referralRate', 0.22, 'urgentRate', 0.05, 'recaptureRate', 0.08, ...
    'dualReadRate', 0.35, 'auditRate', 0.05, 'serviceCV', 0.35, 'seed', 42);
end

function x = exprnd_(mu)
% Toolbox-free exponential sample.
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
