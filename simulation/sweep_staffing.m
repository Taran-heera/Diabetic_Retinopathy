function T = sweep_staffing(varargin)
%SWEEP_STAFFING How many graders does a clinic need, with and without the AI?
%   T = sweep_staffing()                               % defaults below
%   T = sweep_staffing('Load', [8 12 16 20 24], 'Graders', 1:4, 'Seeds', 50)
%   T = sweep_staffing('UseModelRates', true)          % rates from the trained model
%
%   For every (patients/hour, graders) pair runs main_simulation over many
%   seeds with the AI on and off, and reports the mean grader wait and
%   utilisation. Writes simulation/results/staffing_sweep.csv and a figure
%   (one panel per grader count, mean wait vs patient load, AI vs no AI).
opts = struct('Load', [8 12 16 20 24 28], 'Graders', 1:3, 'Seeds', 40, ...
    'UseModelRates', false, 'Plot', true);
for k = 1:2:numel(varargin), opts.(varargin{k}) = varargin{k+1}; end
base = struct();
if opts.UseModelRates
    r = load_model_rates();
    base.referralRate = r.referralRate; base.urgentRate = r.urgentRate; base.dualReadRate = r.dualReadRate;
end

cols = {'PatientsPerHour', 'Graders', 'AI', 'MeanWaitMin', 'P90WaitMin', ...
    'GraderUtilization', 'MeanTurnaroundMin'};
rows = zeros(0, numel(cols));
for g = opts.Graders
    for lam = opts.Load
        for ai = [true false]
            w = zeros(opts.Seeds, 1); u = w; ta = w;
            for s = 1:opts.Seeds
                p = base; p.patientsPerHour = lam; p.specialists = g; p.aiEnabled = ai; p.seed = s;
                out = main_simulation(p);
                w(s) = out.averageSpecialistWaitSeconds / 60;
                u(s) = out.specialistUtilization;
                ta(s) = out.averageCompletionSeconds / 60;
            end
            rows(end+1, :) = [lam, g, ai, mean(w), prctile_(w, 90), mean(u), mean(ta)]; %#ok<AGROW>
        end
    end
end

outDir = fullfile(fileparts(mfilename('fullpath')), 'results');
if ~isfolder(outDir), mkdir(outDir); end
writeCsv(fullfile(outDir, 'staffing_sweep.csv'), cols, rows);
fprintf('%16s', cols{:}); fprintf('\n');
fprintf([repmat('%16.2f', 1, numel(cols)) '\n'], rows.');
if opts.Plot, plotSweep(rows, opts, outDir); end
if exist('OCTAVE_VERSION', 'builtin')
    T = cell2struct(num2cell(rows, 1), cols, 2);          % struct of columns
else
    T = array2table(rows, 'VariableNames', cols);         % MATLAB table
    T.AI = logical(T.AI);
end
end

function writeCsv(path, cols, rows)
fid = fopen(path, 'w');
fprintf(fid, '%s\n', strjoin(cols, ','));
fprintf(fid, [strjoin(repmat({'%.4f'}, 1, numel(cols)), ',') '\n'], rows.');
fclose(fid);
end

function plotSweep(rows, opts, outDir)
% One panel per grader count; same y-axis on every panel; two series (AI on / off).
LOAD = 1; GRADERS = 2; AI = 3; WAIT = 4;
aiColor = [37 125 224] / 255;    % series 1 (#257de0)
noAiColor = [244 114 48] / 255;  % series 2 (#f47230)
ink = [0.25 0.25 0.25];
nG = numel(opts.Graders);
fig = figure('Color', 'w', 'Name', 'Staffing sweep', 'Position', [100 100 380 * nG 400]);
yMax = max(rows(:, WAIT)) * 1.08;
for k = 1:nG
    ax = subplot(1, nG, k);
    hold(ax, 'on');
    g = opts.Graders(k);
    on = rows(rows(:, GRADERS) == g & rows(:, AI) == 1, :);
    off = rows(rows(:, GRADERS) == g & rows(:, AI) == 0, :);
    h1 = plot(ax, on(:, LOAD), on(:, WAIT), '-o', 'Color', aiColor, 'LineWidth', 2, ...
        'MarkerSize', 6, 'MarkerFaceColor', aiColor, 'MarkerEdgeColor', 'w');
    h2 = plot(ax, off(:, LOAD), off(:, WAIT), '-s', 'Color', noAiColor, 'LineWidth', 2, ...
        'MarkerSize', 6, 'MarkerFaceColor', noAiColor, 'MarkerEdgeColor', 'w');
    ylim(ax, [0 yMax]);
    xlim(ax, [min(opts.Load) - 1, max(opts.Load) + 1]);
    grid(ax, 'on'); box(ax, 'off');
    set(ax, 'XColor', ink, 'YColor', ink, 'GridColor', [0.85 0.85 0.85], 'GridAlpha', 1, 'FontSize', 10);
    title(ax, sprintf('%d grader%s', g, plural(g)), 'FontWeight', 'normal', 'Color', ink);
    xlabel(ax, 'Patients per hour');
    if k == 1, ylabel(ax, 'Mean wait for a grader (min)'); end
    if k == nG   % the panel with the most staff has the emptiest upper area
        legend(ax, [h1 h2], {'With AI triage', 'Without AI'}, ...
            'Location', 'northeast', 'Box', 'off');
    end
end
png = fullfile(outDir, 'staffing_sweep.png');
if isfile(png), delete(png); end
print(fig, png, '-dpng', '-r150');
if isfile(png), fprintf('Saved %s\n', png); else, warning('Chart not saved: %s', png); end
end

function s = plural(n)
if n == 1, s = ''; else, s = 's'; end
end

function q = prctile_(v, pct)
% Toolbox-free percentile (nearest rank).
v = sort(v(:));
q = v(max(1, ceil(pct / 100 * numel(v))));
end
