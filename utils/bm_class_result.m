function row = bm_class_result(solver, args)
% One timed staircase, including all rank lifts and certificate calculations.
started = tic;
[~,lower,f,h] = feval(solver,args{:});
row = struct('wall_s',toc(started),'bm',f.bm,'lb',lower,'status',f.status, ...
    'epsilon_feas',f.epsilon_feas,'epsilon_gap',f.epsilon_gap);
row.fallback_ran = f.fallback_ran;
row.fallback_preset = f.fallback_preset;
row.selected_attempt = f.selected_attempt;
row.attempts = f.attempts;
row.ranks = cellfun(@(step) step.r,h);
row.iters = cellfun(@(step) step.iter,h);
row.total_iters = sum(row.iters);
end
