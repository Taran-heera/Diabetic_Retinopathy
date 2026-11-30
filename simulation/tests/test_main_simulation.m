function tests = test_main_simulation
%TEST_MAIN_SIMULATION Unit tests for the screening DES.
%   Run from the project root:   results = runtests('simulation/tests')
tests = functiontests(localfunctions);
end

function setupOnce(testCase)
here = fileparts(mfilename('fullpath'));
testCase.TestData.simDir = fileparts(here);
addpath(testCase.TestData.simDir);
end

function teardownOnce(testCase)
rmpath(testCase.TestData.simDir);
end

function testSameSeedIsReproducible(testCase)
a = main_simulation(struct('seed', 7));
b = main_simulation(struct('seed', 7));
verifyEqual(testCase, a, b);
end

function testDifferentSeedsDiffer(testCase)
a = main_simulation(struct('seed', 1));
b = main_simulation(struct('seed', 2));
verifyNotEqual(testCase, a.averageCompletionSeconds, b.averageCompletionSeconds);
end

function testOutputsAreSane(testCase)
r = main_simulation(struct());
verifyGreaterThan(testCase, r.patients, 0);
verifyGreaterThanOrEqual(testCase, r.cameraUtilization, 0);
verifyLessThanOrEqual(testCase, r.cameraUtilization, 1);
verifyLessThanOrEqual(testCase, r.specialistUtilization, 1);
verifyGreaterThanOrEqual(testCase, r.p90CompletionSeconds, 0);
verifyEqual(testCase, r.urgentPatients + r.flaggedPatients + r.routinePatients, r.patients);
verifyTrue(testCase, ischar(r.bottleneck));
end

function testWithoutAiEveryPatientIsRead(testCase)
r = main_simulation(struct('aiEnabled', false));
verifyEqual(testCase, r.humanReads, r.patients);
verifyEqual(testCase, r.readsPerPatient, 1);
end

function testAiReducesHumanWorkload(testCase)
withAi = avgKpi(struct(), 'humanReads', 30);
withoutAi = avgKpi(struct('aiEnabled', false), 'humanReads', 30);
verifyLessThan(testCase, withAi, withoutAi);
end

function testMoreGradersCutWaits(testCase)
one = avgKpi(struct('patientsPerHour', 20, 'aiEnabled', false), 'averageSpecialistWaitSeconds', 30);
three = avgKpi(struct('patientsPerHour', 20, 'aiEnabled', false, 'specialists', 3), ...
    'averageSpecialistWaitSeconds', 30);
verifyLessThan(testCase, three, one);
end

function testNoRecapturesWhenRateIsZero(testCase)
r = main_simulation(struct('recaptureRate', 0));
verifyEqual(testCase, r.recaptures, 0);
end

function testUrgentPatientsWaitLessThanAverage(testCase)
p = struct('patientsPerHour', 20, 'urgentRate', 0.1, 'referralRate', 0.4);
urgent = avgKpi(p, 'urgentWaitSeconds', 30);
overall = avgKpi(p, 'averageSpecialistWaitSeconds', 30);
verifyLessThan(testCase, urgent, overall);
end

function testModelRatesFromCard(testCase)
card = fullfile(testCase.TestData.simDir, '..', 'models', 'retinagrade_b3_card.json');
assumeTrue(testCase, isfile(card), 'No trained model card present.');
r = load_model_rates(card);
verifyGreaterThan(testCase, r.referralRate, 0);
verifyLessThanOrEqual(testCase, r.urgentRate, r.referralRate);
verifyGreaterThanOrEqual(testCase, r.dualReadRate, 0);
verifyLessThanOrEqual(testCase, r.dualReadRate, 1);
out = main_simulation(struct(), r);
verifyEqual(testCase, out.referralRate, r.referralRate);
end

function testInvalidRatesAreRejected(testCase)
verifyError(testCase, @() main_simulation(struct('referralRate', 1.5)), ?MException);
verifyError(testCase, @() main_simulation(struct('urgentRate', 0.5, 'referralRate', 0.2)), ?MException);
end

% ------------------------------------------------------------------------
function m = avgKpi(params, field, n)
% Mean of one KPI over seeds 1..n.
v = zeros(n, 1);
for s = 1:n
    params.seed = s;
    r = main_simulation(params);
    v(s) = r.(field);
end
m = mean(v);
end
