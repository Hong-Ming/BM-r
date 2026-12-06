function bm_octave_worker()
% Restore the caller's search path, including its loaded IPOPT MEX bridge.
task = load(getenv('BMR_CLASS_TASK'));
path(task.search_path);
row = bm_class_result(task.solver,task.args);
save(task.output,'row','-v7');
end
