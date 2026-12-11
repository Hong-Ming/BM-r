function [options,warm_duals,lift_options] = bm_preset(name)
% IPOPT overrides for one staircase attempt (same names as bmr.presets).
options = struct();
warm_duals = false;
lift_options = struct();
switch name
    case 'default'
        options.mu_strategy = 'adaptive';
    case {'monotone_small_mu','monotone_warm_lift','monotone_warm_lift_negcurv','monotone_gentle_lift'}
        options = struct('mu_strategy','monotone','mu_init',1e-3);
        warm_duals = ~strcmp(name,'monotone_small_mu');
        if strcmp(name,'monotone_warm_lift_negcurv'), options.neg_curv_test_tol = 1e-10; end
        if strcmp(name,'monotone_gentle_lift')
            options.perturb_inc_fact = 1.5;
            options.perturb_inc_fact_first = 2.0;
            lift_options.mu_init = 1e-5;
        end
    case 'adaptive_loqo'
        options = struct('mu_strategy','adaptive','mu_oracle','loqo');
    case 'default_negcurv'
        options.mu_strategy = 'adaptive';
        options.neg_curv_test_tol = 1e-10;
    case 'adaptive_probing_affine'
        options = struct('mu_strategy','adaptive','mu_oracle','probing','corrector_type','affine');
    otherwise
        error('Unknown BM preset "%s"',name);
end
end
