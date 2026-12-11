function p = bm_solver_params(p)
% Resolve the paper's primary and retry policies for solvers and benchmarks.
if ~isfield(p,'Preset'), p.Preset = 'monotone_warm_lift'; end
if ~isfield(p,'FallbackPreset'), p.FallbackPreset = 'adaptive_loqo'; end
[options,warm_duals,lift_options] = bm_preset(p.Preset);
if ~isfield(p,'WarmStartDuals'), p.WarmStartDuals = warm_duals; end
p.IpoptOptions = merge_options(options,p,'IpoptOptions');
p.LiftIpoptOptions = merge_options(lift_options,p,'LiftIpoptOptions');
if ~isempty(p.FallbackPreset), bm_preset(p.FallbackPreset); end
end

function options = merge_options(options,p,name)
if isfield(p,name)
    overrides = p.(name);
    assert(isstruct(overrides),'%s must be a struct',name);
    fields = fieldnames(overrides);
    for k = 1:numel(fields)
        options.(fields{k}) = overrides.(fields{k});
    end
end
end
