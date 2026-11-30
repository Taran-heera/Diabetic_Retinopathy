function d = default_parameters()
%DEFAULT_PARAMETERS Default screening-clinic parameters (same as SimulationRequest in Python).
%   Times are in seconds, rates are fractions of patients.
d = struct( ...
    'patientsPerHour', 12, ...     % Poisson arrival rate
    'hours', 8, ...                % session length
    'cameras', 2, ...              % fundus cameras / photographers
    'specialists', 1, ...          % graders (ophthalmologists / optometrists)
    'captureSeconds', 120, ...     % mean photo capture time
    'aiEnabled', true, ...
    'aiSeconds', 4, ...            % model inference time
    'specialistSeconds', 240, ...  % mean human read time
    'networkSeconds', 2, ...       % upload latency
    'referralRate', 0.22, ...      % AI flags referable (incl. urgent)
    'urgentRate', 0.05, ...        % AI flags severe NPDR / PDR
    'recaptureRate', 0.08, ...     % photo ungradable -> retake
    'dualReadRate', 0.35, ...      % flagged cases needing a second reader
    'auditRate', 0.05, ...         % routine cases sampled for human QA
    'serviceCV', 0.35, ...         % coefficient of variation of service times
    'seed', 42);
end
