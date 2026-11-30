%RUN_ALL One-command check of the MATLAB side of RetinaGuard.
%   From MATLAB, in the project root:   run('simulation/run_all.m')
%
%   1. unit tests            (simulation/tests)
%   2. cross-validation      (MATLAB vs Python simulator distributions)
%   3. trained-model rates   (models/retinagrade_b3_card.json)
%   4. staffing sweep        (simulation/results/staffing_sweep.csv + .png)
%   5. Simulink / SimEvents  (simulation/dr_screening_pathway.slx, simulated once)
simDir = fileparts(mfilename('fullpath'));
addpath(simDir);
fprintf('\n=== 1. Unit tests ===\n');
testResults = runtests(fullfile(simDir, 'tests'));
disp(table(testResults));

fprintf('\n=== 2. Cross-validation against Python ===\n');
xv = cross_validate(200);

fprintf('\n=== 3. Rates implied by the trained model ===\n');
rates = load_model_rates();
disp(rates);
withModel = main_simulation(struct(), rates);
fprintf('With model rates: %d patients, mean turnaround %.1f min, %.2f reads/patient, grader util %.0f%%\n', ...
    withModel.patients, withModel.averageCompletionSeconds / 60, withModel.readsPerPatient, ...
    100 * withModel.specialistUtilization);

fprintf('\n=== 4. Staffing sweep ===\n');
sweep = sweep_staffing('UseModelRates', true);

fprintf('\n=== 5. Simulink model ===\n');
if license('test', 'Simulink') && ~isempty(ver('simulink'))
    [modelName, simOut] = build_screening_simulink(struct(), 'UseModelRates', true, 'Run', true);
    fprintf('Built and simulated %s\n', modelName);
else
    fprintf('Simulink not installed - skipped.\n');
end

fprintf('\nSummary: %d/%d tests passed, cross-validation %s.\n', ...
    sum([testResults.Passed]), numel(testResults), ternary(all(xv.Pass), 'PASSED', 'FAILED'));

function out = ternary(c, a, b)
if c, out = a; else, out = b; end
end
