function rates = load_model_rates(cardPath, split)
%LOAD_MODEL_RATES Triage rates implied by the trained model's card.
%   rates = load_model_rates()                         % models/retinagrade_b3_card.json, 'val'
%   rates = load_model_rates(cardPath, 'test')
%
%   Converts the model's measured performance into the pathway rates that
%   main_simulation / build_screening_simulink need:
%     referralRate - share of patients the AI flags as referable at the
%                    calibrated operating point:
%                    sens*prevalence + (1 - spec)*(1 - prevalence)
%     urgentRate   - share predicted Severe NPDR or Proliferative DR
%     dualReadRate - share of AI outputs that are ambiguous (conformal set has
%                    more than one grade). Approximated as avgSetSize - 1,
%                    which is exact when sets hold at most two grades.
%   The 'val' split (EyePACS-like screening population) is the default because
%   the APTOS test split is enriched for disease.
if nargin < 1 || isempty(cardPath)
    here = fileparts(mfilename('fullpath'));
    cardPath = fullfile(here, '..', 'models', 'retinagrade_b3_card.json');
end
if nargin < 2 || isempty(split), split = 'val'; end
card = jsondecode(fileread(cardPath));
e = card.evaluation.(split);
C = double(e.confusion_matrix);           % rows = true grade, cols = predicted grade
n = sum(C(:));
prevalence = sum(sum(C(3:5, :))) / n;     % true referable (>= moderate NPDR)
sens = e.referable_sensitivity_at_op;
spec = e.referable_specificity_at_op;

rates = struct();
rates.referralRate = sens * prevalence + (1 - spec) * (1 - prevalence);
rates.urgentRate = min(sum(sum(C(:, 4:5))) / n, rates.referralRate);
rates.dualReadRate = min(1, max(0, e.conformal_avg_set_size - 1));
rates.prevalence = prevalence;
rates.sensitivity = sens;
rates.specificity = spec;
rates.source = sprintf('%s %s (%s, n=%d)', card.model, card.version, split, n);
end
