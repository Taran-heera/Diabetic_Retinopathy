function [modelName, simOut] = build_screening_simulink(p, varargin)
%BUILD_SCREENING_SIMULINK Generate a SimEvents model of the DR screening pathway.
%   modelName = build_screening_simulink()                 % default parameters
%   modelName = build_screening_simulink(params)           % same struct as main_simulation
%   [m, out]  = build_screening_simulink(params, 'Run', true, 'UseModelRates', true)
%
%   Options
%     'Run'           (false) simulate after building and return the SimulationOutput
%     'UseModelRates' (false) take referral / urgent / dual-read rates from the
%                             trained model card (load_model_rates)
%     'Open'          (true)  open the diagram
%
%   With SimEvents installed this builds an entity-flow model:
%
%     Patient Arrivals -> Arrival Merge -> Camera Queue -> Fundus Camera (c)
%        -> Quality Gate --(ungradable, < 3 tries)--> back to Arrival Merge
%        -> AI Triage (assigns Route / Priority / ReadsLeft)
%        -> Triage Switch
%             1: Grader Merge -> Grader Queue (priority) -> Ophthalmologist (s)
%                  -> Read Switch --(second read needed)--> back to Grader Merge
%                  -> Reviewed
%             2: Discharged (routine, not audited)
%
%   Triage (same logic as main_simulation.m):
%     urgent  : 2 reads, priority 0
%     flagged : 1 read, 2 with probability dualReadRate, priority 1
%     routine : 1 audit read with probability auditRate (priority 2), else discharged
%     AI off  : every patient 1 read, FIFO
%   Second reads are sequential here (re-queued), whereas main_simulation
%   queues both reads at once; use main_simulation for the headline numbers
%   and this model for the animated / inspectable pathway.
%
%   Without SimEvents it falls back to a Simulink model whose MATLAB Function
%   block calls main_simulation (via sim_kpis) and displays the KPIs.
%
%   Requires MATLAB + Simulink (+ SimEvents for the entity-flow model).
%   Block parameter names follow the R2019b+ SimEvents library; any name the
%   installed release does not know is skipped with a message, not an error.
opts = struct('Run', false, 'UseModelRates', false, 'Open', true);
for k = 1:2:numel(varargin), opts.(varargin{k}) = varargin{k+1}; end
if nargin < 1 || isempty(p), p = struct(); end
d = default_parameters();
f = fieldnames(d);
for k = 1:numel(f), if ~isfield(p, f{k}), p.(f{k}) = d.(f{k}); end, end
if opts.UseModelRates
    r = load_model_rates();
    p.referralRate = r.referralRate; p.urgentRate = r.urgentRate; p.dualReadRate = r.dualReadRate;
    fprintf('Using model rates from %s: referral %.3f, urgent %.3f, dual-read %.3f\n', ...
        r.source, r.referralRate, r.urgentRate, r.dualReadRate);
end

modelName = 'dr_screening_pathway';
if bdIsLoaded(modelName), close_system(modelName, 0); end
new_system(modelName);
set_param(modelName, 'StopTime', num2str(p.hours * 3600));

hasSimEvents = license('test', 'SimEvents') && ~isempty(ver('simevents'));
if hasSimEvents
    buildSimEvents(modelName, p);
else
    warning('build_screening_simulink:NoSimEvents', ...
        'SimEvents not available - building Simulink shell around main_simulation.');
    buildShell(modelName, p);
end
try
    Simulink.BlockDiagram.arrangeSystem(modelName);   % R2018b+
catch
end
save_system(modelName, fullfile(fileparts(mfilename('fullpath')), [modelName '.slx']));
if opts.Open, open_system(modelName); end

simOut = [];
if opts.Run
    simOut = sim(modelName);
    if hasSimEvents
        reportCounts(simOut);
    end
end
end

% ------------------------------------------------------------------------
function buildSimEvents(m, p)
lib = 'simevents';
blk = @(name) [m '/' name];
lognormal = @(mu) sprintf('s2 = log(1 + %g^2);\ndt = %g * exp(sqrt(s2) * randn() - s2 / 2);', p.serviceCV, mu);

% --- arrivals ------------------------------------------------------------
add_block([lib '/Entity Generator'], blk('Patient Arrivals'), 'Position', [30 100 110 150]);
setIf(blk('Patient Arrivals'), 'TimeSource', 'MATLAB action');
setIf(blk('Patient Arrivals'), 'IntergenerationTimeAction', ...
    sprintf('dt = -%g * log(rand());', 3600 / p.patientsPerHour));
setIf(blk('Patient Arrivals'), 'EntityType', 'Structured');
setIf(blk('Patient Arrivals'), 'EntityTypeName', 'Patient');
% Attempt: photo tries so far; Gate: 1 = gradable, 2 = retake
% Route: 1 = to graders, 2 = discharge; Priority: 0 urgent .. 2 routine
% ReadsLeft: human reads still needed; Next: 1 = finished, 2 = another read
setIf(blk('Patient Arrivals'), 'AttributeName', 'Attempt|Gate|Route|Priority|ReadsLeft|Next');
setIf(blk('Patient Arrivals'), 'AttributeInitialValue', '0|1|2|2|0|1');
set_param(m, 'InitFcn', sprintf('rng(%d, ''twister'');', p.seed));   % repeatable runs

add_block([lib '/Entity Input Switch'], blk('Arrival Merge'), 'Position', [150 95 200 155]);
setIf(blk('Arrival Merge'), 'NumberInputPorts', '2');
setIf(blk('Arrival Merge'), 'ActivePortSelection', 'All');

% --- capture with quality gate -------------------------------------------
add_block([lib '/Entity Queue'], blk('Camera Queue'), 'Position', [240 100 320 150]);
setIf(blk('Camera Queue'), 'Capacity', 'inf');
add_block([lib '/Entity Server'], blk('Fundus Camera'), 'Position', [360 100 440 150]);
setIf(blk('Fundus Camera'), 'Capacity', num2str(p.cameras));
setIf(blk('Fundus Camera'), 'ServiceTimeSource', 'MATLAB action');
setIf(blk('Fundus Camera'), 'ServiceTimeAction', lognormal(p.captureSeconds));
setIf(blk('Fundus Camera'), 'ExitAction', sprintf([ ...
    'entity.Attempt = entity.Attempt + 1;\n' ...
    'if entity.Attempt < 3 && rand() < %g, entity.Gate = 2; else, entity.Gate = 1; end'], ...
    p.recaptureRate));

add_block([lib '/Entity Output Switch'], blk('Quality Gate'), 'Position', [480 95 540 155]);
setIf(blk('Quality Gate'), 'NumberOutputPorts', '2');
setIf(blk('Quality Gate'), 'SwitchingCriterion', 'From attribute');
setIf(blk('Quality Gate'), 'SwitchAttributeName', 'Gate');

% --- AI triage -------------------------------------------------------------
add_block([lib '/Entity Server'], blk('AI Triage'), 'Position', [580 100 660 150]);
setIf(blk('AI Triage'), 'Capacity', 'inf');
setIf(blk('AI Triage'), 'ServiceTimeSource', 'Dialog');
setIf(blk('AI Triage'), 'ServiceTimeValue', num2str(p.aiSeconds + p.networkSeconds));
if p.aiEnabled
    triage = sprintf([ ...
        'u = rand();\n' ...
        'if u < %g\n' ...
        '    entity.Route = 1; entity.Priority = 0; entity.ReadsLeft = 2;\n' ...
        'elseif u < %g\n' ...
        '    entity.Route = 1; entity.Priority = 1; entity.ReadsLeft = 1 + (rand() < %g);\n' ...
        'elseif rand() < %g\n' ...
        '    entity.Route = 1; entity.Priority = 2; entity.ReadsLeft = 1;\n' ...
        'else\n' ...
        '    entity.Route = 2; entity.Priority = 2; entity.ReadsLeft = 0;\n' ...
        'end'], p.urgentRate, p.referralRate, p.dualReadRate, p.auditRate);
else
    triage = 'entity.Route = 1; entity.Priority = 1; entity.ReadsLeft = 1;';
end
setIf(blk('AI Triage'), 'ExitAction', triage);

add_block([lib '/Entity Output Switch'], blk('Triage Switch'), 'Position', [700 95 760 155]);
setIf(blk('Triage Switch'), 'NumberOutputPorts', '2');
setIf(blk('Triage Switch'), 'SwitchingCriterion', 'From attribute');
setIf(blk('Triage Switch'), 'SwitchAttributeName', 'Route');

% --- human grading ---------------------------------------------------------
add_block([lib '/Entity Input Switch'], blk('Grader Merge'), 'Position', [800 35 850 95]);
setIf(blk('Grader Merge'), 'NumberInputPorts', '2');
setIf(blk('Grader Merge'), 'ActivePortSelection', 'All');
add_block([lib '/Entity Queue'], blk('Grader Queue'), 'Position', [890 40 970 90]);
setIf(blk('Grader Queue'), 'Capacity', 'inf');
setIf(blk('Grader Queue'), 'QueueType', 'Priority');
setIf(blk('Grader Queue'), 'PriorityAttributeName', 'Priority');
setIf(blk('Grader Queue'), 'PriorityOrder', 'Ascending');
add_block([lib '/Entity Server'], blk('Ophthalmologist'), 'Position', [1010 40 1090 90]);
setIf(blk('Ophthalmologist'), 'Capacity', num2str(p.specialists));
setIf(blk('Ophthalmologist'), 'ServiceTimeSource', 'MATLAB action');
setIf(blk('Ophthalmologist'), 'ServiceTimeAction', lognormal(p.specialistSeconds));
setIf(blk('Ophthalmologist'), 'ExitAction', sprintf([ ...
    'entity.ReadsLeft = entity.ReadsLeft - 1;\n' ...
    'if entity.ReadsLeft > 0, entity.Next = 2; else, entity.Next = 1; end']));

add_block([lib '/Entity Output Switch'], blk('Read Switch'), 'Position', [1130 35 1190 95]);
setIf(blk('Read Switch'), 'NumberOutputPorts', '2');
setIf(blk('Read Switch'), 'SwitchingCriterion', 'From attribute');
setIf(blk('Read Switch'), 'SwitchAttributeName', 'Next');

add_block([lib '/Entity Terminator'], blk('Reviewed'), 'Position', [1230 45 1280 85]);
add_block([lib '/Entity Terminator'], blk('Discharged'), 'Position', [800 160 850 200]);

% --- wiring ----------------------------------------------------------------
add_line(m, 'Patient Arrivals/1', 'Arrival Merge/1', 'autorouting', 'on');
add_line(m, 'Arrival Merge/1',    'Camera Queue/1',  'autorouting', 'on');
add_line(m, 'Camera Queue/1',     'Fundus Camera/1', 'autorouting', 'on');
add_line(m, 'Fundus Camera/1',    'Quality Gate/1',  'autorouting', 'on');
add_line(m, 'Quality Gate/1',     'AI Triage/1',     'autorouting', 'on');
add_line(m, 'Quality Gate/2',     'Arrival Merge/2', 'autorouting', 'on');   % retake loop
add_line(m, 'AI Triage/1',        'Triage Switch/1', 'autorouting', 'on');
add_line(m, 'Triage Switch/1',    'Grader Merge/1',  'autorouting', 'on');
add_line(m, 'Triage Switch/2',    'Discharged/1',    'autorouting', 'on');
add_line(m, 'Grader Merge/1',     'Grader Queue/1',  'autorouting', 'on');
add_line(m, 'Grader Queue/1',     'Ophthalmologist/1', 'autorouting', 'on');
add_line(m, 'Ophthalmologist/1',  'Read Switch/1',   'autorouting', 'on');
add_line(m, 'Read Switch/1',      'Reviewed/1',      'autorouting', 'on');
add_line(m, 'Read Switch/2',      'Grader Merge/2',  'autorouting', 'on');   % second read

% --- optional statistics: entity counts at the two exits --------------------
addCounter(m, 'Reviewed', 'reviewedCount', [1230 120 1300 140]);
addCounter(m, 'Discharged', 'dischargedCount', [800 230 870 250]);
annotate(m, p);
end

function addCounter(m, terminator, varName, pos)
% Expose a terminator's "number of entities arrived" port and log it to the workspace.
setIf([m '/' terminator], 'NumberEntitiesArrived', 'on');
try
    add_block('simulink/Sinks/To Workspace', [m '/' varName], 'VariableName', varName, ...
        'SaveFormat', 'Timeseries', 'Position', pos);
    add_line(m, [terminator '/1'], [varName '/1'], 'autorouting', 'on');
catch err
    fprintf(2, 'Counter for %s not added (%s)\n', terminator, err.message);
    if getSimulinkBlockHandle([m '/' varName]) > 0, delete_block([m '/' varName]); end
end
end

function annotate(m, p)
txt = sprintf(['DR screening pathway | %g patients/h, %d cameras, %d graders | ' ...
    'referral %.1f%%, urgent %.1f%%, dual read %.0f%%, audit %.0f%%, AI %s'], ...
    p.patientsPerHour, p.cameras, p.specialists, 100 * p.referralRate, 100 * p.urgentRate, ...
    100 * p.dualReadRate, 100 * p.auditRate, mat2str(logical(p.aiEnabled)));
try
    Simulink.Annotation([m '/' txt]);
catch
end
end

% ------------------------------------------------------------------------
function buildShell(m, p)
% Simulink-only fallback: a MATLAB Function block runs main_simulation once.
assignin('base', 'drScreeningParams', p);
add_block('simulink/User-Defined Functions/MATLAB Function', [m '/Screening DES'], ...
    'Position', [180 80 470 200]);
rt = sfroot;
chart = rt.find('-isa', 'Stateflow.EMChart', 'Path', [m '/Screening DES']);
if ~isempty(chart)
    chart.Script = sprintf([ ...
        'function kpi = fcn(seed)\n' ...
        '%% [mean turnaround s, mean grader wait s, reads/patient, grader utilisation]\n' ...
        'coder.extrinsic(''sim_kpis'');\n' ...
        'kpi = zeros(4, 1);\n' ...
        'kpi = sim_kpis(seed);\n']);
end
add_block('simulink/Sources/Constant', [m '/Seed'], 'Value', num2str(p.seed), ...
    'Position', [40 125 100 155]);
add_block('simulink/Sinks/Display', [m '/KPIs'], 'Position', [550 110 680 170]);
add_line(m, 'Seed/1', 'Screening DES/1');
add_line(m, 'Screening DES/1', 'KPIs/1');
set_param(m, 'StopTime', '0');
end

function reportCounts(simOut)
names = {'reviewedCount', 'dischargedCount'};
for k = 1:numel(names)
    try
        ts = simOut.get(names{k});
        fprintf('%-16s %d\n', names{k}, round(ts.Data(end)));
    catch
    end
end
end

function setIf(block, name, value)
% Set a block parameter when it exists in this SimEvents release.
try
    set_param(block, name, value);
catch err
    fprintf(2, 'Skipped %s.%s (%s)\n', get_param(block, 'Name'), name, err.message);
end
end
