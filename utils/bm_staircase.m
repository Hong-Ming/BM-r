function [U,lb,f,history] = bm_staircase(solve,pgd,W,b,c,image,radius,p)
% Run both attempts with the same first factor, rank cap and neuron bounds.
[W,b,c,image,radius,p,ell,n] = check_inputs(W,b,c,image,radius,p);
if ~isempty(p.Seed), rng(p.Seed); end
[u0,margin] = initial_activations(pgd,W,b,c,image,radius,p);
v0 = p.InitV0;
if isempty(v0), v0 = 1e-10*randn(numel(u0),p.StartSearchRank-1); end
feas_tol = 1e-6;
args = {W,b,c,image,radius,ell,n,[u0; v0(:)],margin,feas_tol};
[U,lb,f,history] = solve(args{:},p);
attempts = {summary(lb,f,history)};
selected = 'primary';
if ~isempty(p.FallbackPreset) && history{end}.r == p.MaxSearchRank && f.epsilon_feas > feas_tol
    [p.IpoptOptions,p.WarmStartDuals] = bm_preset(p.FallbackPreset);
    p.LiftIpoptOptions = struct();
    [other_U,other_lb,other_f,other_history] = solve(args{:},p);
    attempts{2} = summary(other_lb,other_f,other_history);
    tighter = isfinite(other_lb) && (~isfinite(lb) || other_lb > lb);
    smaller_rank_tie = other_lb == lb && other_history{end}.r < history{end}.r;
    if tighter || smaller_rank_tie
        U = other_U;
        lb = other_lb;
        f = other_f;
        history = other_history;
        selected = 'fallback';
    end
end
f.fallback_ran = numel(attempts) == 2;
f.fallback_preset = p.FallbackPreset;
f.selected_attempt = selected;
f.attempts = attempts;
end

function a = summary(lb,f,history)
a = struct('lb',lb,'ranks',cellfun(@(h) h.r,history),'iters',cellfun(@(h) h.iter,history), ...
           'status',f.status,'epsilon_feas',f.epsilon_feas);
end
