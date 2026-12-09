function p = bm_solver_params(p)
% Resolve the paper's primary and retry policies for solvers and benchmarks.
if ~isfield(p,'Preset'), p.Preset = 'monotone_warm_lift'; end
if ~isfield(p,'FallbackPreset'), p.FallbackPreset = 'adaptive_loqo'; end
[options,warm_duals] = bm_preset(p.Preset);
if ~isfield(p,'WarmStartDuals'), p.WarmStartDuals = warm_duals; end
if isfield(p,'IpoptOptions')
    assert(isstruct(p.IpoptOptions),'IpoptOptions must be a struct');
    fields = fieldnames(p.IpoptOptions);
    for k = 1:numel(fields)
        options.(fields{k}) = p.IpoptOptions.(fields{k});
    end
end
p.IpoptOptions = options;
if ~isempty(p.FallbackPreset), bm_preset(p.FallbackPreset); end
end
