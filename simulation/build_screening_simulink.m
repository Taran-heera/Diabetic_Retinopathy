function modelName = build_screening_simulink(p)
%BUILD_SCREENING_SIMULINK Generate a SimEvents model of the DR screening pathway.
%   modelName = build_screening_simulink()        % default parameters
%   modelName = build_screening_simulink(params)  % same struct as main_simulation
%
%   With SimEvents installed this builds a true entity-flow model:
%     Patient Generator (Poisson) -> Camera Queue -> Camera Server (c)
%       -> AI Triage (attribute 'route') -> Output Switch
%            route 1 (urgent/flagged) -> Priority Queue -> Grader Server (s) -> Referred
%            route 2 (routine)        -> Discharged
%   Without SimEvents it falls back to a Simulink shell that calls
%   main_simulation through a MATLAB Function block.
%
%   NOTE (follow-up): requires a licensed MATLAB + Simulink (+ SimEvents).
%   Block parameter names follow the R2023b+ SimEvents library.
if nargin < 1, p = struct(); end
d = struct('patientsPerHour', 12, 'cameras', 2, 'specialists', 1, 'captureSeconds', 120, ...
    'specialistSeconds', 240, 'referralRate', 0.22, 'urgentRate', 0.05, 'hours', 8);
f = fieldnames(d);
for k = 1:numel(f), if ~isfield(p, f{k}), p.(f{k}) = d.(f{k}); end, end

modelName = 'dr_screening_pathway';
if bdIsLoaded(modelName), close_system(modelName, 0); end
new_system(modelName);
set_param(modelName, 'StopTime', num2str(p.hours * 3600));

if license('test', 'SimEvents') && ~isempty(ver('simevents'))
    buildSimEvents(modelName, p);
else
    warning('build_screening_simulink:NoSimEvents', ...
        'SimEvents not available - building Simulink shell around main_simulation.');
    buildShell(modelName);
end
save_system(modelName, fullfile(fileparts(mfilename('fullpath')), [modelName '.slx']));
open_system(modelName);
end

% ------------------------------------------------------------------------
function buildSimEvents(m, p)
lib = 'simevents';
blk = @(name) [m '/' name];

add_block([lib '/Entity Generator'], blk('Patient Arrivals'), 'Position', [30 100 110 150]);
setIf(blk('Patient Arrivals'), 'TimeSource', 'MATLAB action');
setIf(blk('Patient Arrivals'), 'IntergenerationTimeAction', ...
    sprintf('dt = -%g*log(rand());', 3600 / p.patientsPerHour));
setIf(blk('Patient Arrivals'), 'EntityTypeName', 'Patient');
setIf(blk('Patient Arrivals'), 'AttributeName', 'route|priority');
setIf(blk('Patient Arrivals'), 'AttributeInitialValue', '2|2');

add_block([lib '/Entity Queue'], blk('Camera Queue'), 'Position', [160 100 240 150]);
add_block([lib '/Entity Server'], blk('Fundus Camera'), 'Position', [290 100 370 150]);
setIf(blk('Fundus Camera'), 'Capacity', num2str(p.cameras));
setIf(blk('Fundus Camera'), 'ServiceTimeSource', 'MATLAB action');
setIf(blk('Fundus Camera'), 'ServiceTimeAction', sprintf('dt = %g*exp(0.34*randn()-0.058);', p.captureSeconds));

add_block([lib '/Entity Server'], blk('AI Triage'), 'Position', [420 100 500 150]);
setIf(blk('AI Triage'), 'Capacity', 'inf');
setIf(blk('AI Triage'), 'ServiceTimeValue', '6');
% Exit action assigns route/priority from the model's measured referral rates.
setIf(blk('AI Triage'), 'ExitAction', sprintf([ ...
    'u = rand();\n' ...
    'if u < %g, entity.route = 1; entity.priority = 0;\n' ...
    'elseif u < %g, entity.route = 1; entity.priority = 1;\n' ...
    'else, entity.route = 2; entity.priority = 2; end'], p.urgentRate, p.referralRate));

add_block([lib '/Entity Output Switch'], blk('Triage Switch'), 'Position', [550 95 620 155]);
setIf(blk('Triage Switch'), 'NumberOutputPorts', '2');
setIf(blk('Triage Switch'), 'SwitchingCriterion', 'From attribute');
setIf(blk('Triage Switch'), 'SwitchAttributeName', 'route');

add_block([lib '/Entity Queue'], blk('Grader Queue'), 'Position', [680 40 760 90]);
setIf(blk('Grader Queue'), 'QueueType', 'Priority');
setIf(blk('Grader Queue'), 'PriorityAttributeName', 'priority');
add_block([lib '/Entity Server'], blk('Ophthalmologist'), 'Position', [810 40 890 90]);
setIf(blk('Ophthalmologist'), 'Capacity', num2str(p.specialists));
setIf(blk('Ophthalmologist'), 'ServiceTimeSource', 'MATLAB action');
setIf(blk('Ophthalmologist'), 'ServiceTimeAction', sprintf('dt = %g*exp(0.34*randn()-0.058);', p.specialistSeconds));
add_block([lib '/Entity Terminator'], blk('Referred'), 'Position', [940 45 990 85]);
add_block([lib '/Entity Terminator'], blk('Discharged'), 'Position', [680 150 730 190]);

add_line(m, 'Patient Arrivals/1', 'Camera Queue/1');
add_line(m, 'Camera Queue/1', 'Fundus Camera/1');
add_line(m, 'Fundus Camera/1', 'AI Triage/1');
add_line(m, 'AI Triage/1', 'Triage Switch/1');
add_line(m, 'Triage Switch/1', 'Grader Queue/1');
add_line(m, 'Grader Queue/1', 'Ophthalmologist/1');
add_line(m, 'Ophthalmologist/1', 'Referred/1');
add_line(m, 'Triage Switch/2', 'Discharged/1');
end

function buildShell(m)
add_block('simulink/User-Defined Functions/MATLAB Function', [m '/Screening DES'], 'Position', [180 90 470 190]);
rt = sfroot;
chart = rt.find('-isa', 'Stateflow.EMChart', 'Path', [m '/Screening DES']);
if ~isempty(chart)
    chart.Script = sprintf(['function y = fcn(seed)\n' ...
        'coder.extrinsic(''main_simulation'');\n' ...
        'y = 0;\n' ...
        'r = main_simulation(struct(''seed'', seed));\n' ...
        'y = r.averageCompletionSeconds;\n']);
end
add_block('simulink/Sources/Constant', [m '/Seed'], 'Value', '42', 'Position', [40 125 100 155]);
add_block('simulink/Sinks/Display', [m '/Mean turnaround (s)'], 'Position', [550 125 650 155]);
add_line(m, 'Seed/1', 'Screening DES/1');
add_line(m, 'Screening DES/1', 'Mean turnaround (s)/1');
end

function setIf(block, name, value)
% Set a block parameter when it exists in this SimEvents release.
try
    set_param(block, name, value);
catch err
    fprintf(2, 'Skipped %s.%s (%s)\n', get_param(block, 'Name'), name, err.message);
end
end
