function kpi = sim_kpis(seed)
%SIM_KPIS Four headline KPIs from main_simulation, for the Simulink fallback block.
%   kpi = [mean turnaround (s); mean grader wait (s); reads per patient; grader utilisation]
%   Uses the base-workspace struct drScreeningParams when present.
p = struct();
if evalin('base', 'exist(''drScreeningParams'', ''var'')')
    p = evalin('base', 'drScreeningParams');
end
p.seed = seed;
r = main_simulation(p);
kpi = [r.averageCompletionSeconds; r.averageSpecialistWaitSeconds; ...
       r.readsPerPatient; r.specialistUtilization];
end
