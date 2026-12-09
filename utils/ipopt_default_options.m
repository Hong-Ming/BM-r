function options = ipopt_default_options(max_iter, display, extra)
if nargin < 1, max_iter = 1000; end
if nargin < 2, display = true; end
options = struct('max_iter', max_iter, 'tol', 1e-6, 'constr_viol_tol', 1e-6, ...
    'acceptable_tol', 1e-3, 'acceptable_constr_viol_tol', 1e-3, ...
    'linear_solver', 'mumps', ...
    'print_level', 5*double(display), 'sb', 'yes');
if nargin < 3 || ~isfield(extra,'mu_strategy')
    primary = bm_preset('monotone_warm_lift');
    options.mu_strategy = primary.mu_strategy;
    options.mu_init = primary.mu_init;
end
if nargin >= 3
    names = fieldnames(extra);
    for k = 1:numel(names)
        options.(names{k}) = extra.(names{k});
    end
end
end
