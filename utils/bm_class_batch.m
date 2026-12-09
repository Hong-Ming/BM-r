function results = bm_class_batch(solver, inputs, workers)
n = numel(inputs);
results = cell(1,n);
if workers == 1
    results{1} = bm_class_result(solver,inputs{1});
elseif exist('OCTAVE_VERSION','builtin')
    % Each octave-cli starts with its own single-threaded BLAS and MUMPS.
    directory = tempname();
    mkdir(directory);
    cleanup = onCleanup(@() rmdir(directory,'s')); %#ok<NASGU>
    search_path = path();
    executable = fullfile(feval('__octave_config_info__','bindir'),'octave-cli');
    commands = {'pids=""; status=0'};
    for k = 1:n
        args = inputs{k};
        output = fullfile(directory,sprintf('result-%d.mat',k));
        task = fullfile(directory,sprintf('task-%d.mat',k));
        save(task,'args','solver','output','search_path','-v7');
        commands{end+1} = sprintf(['OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ', ...
            'OMP_NUM_THREADS=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 ', ...
            'BMR_CLASS_TASK=%s %s -q --no-init-file --path %s --eval bm_octave_worker ', ...
            '& pids="$pids $!"'],quote(task),quote(executable),quote(fileparts(mfilename('fullpath'))));
    end
    commands{end+1} = 'for pid in $pids; do wait "$pid" || status=1; done; exit "$status"';
    rc = system(strjoin(commands,sprintf('\n')));
    assert(rc == 0,'Octave class worker failed');
    for k = 1:n
        saved = load(fullfile(directory,sprintf('result-%d.mat',k)));
        results{k} = saved.row;
    end
else
    pool = gcp('nocreate');
    if isempty(pool), pool = parpool('local',workers); end
    assert(~isa(pool,'parallel.ThreadPool') && pool.NumWorkers >= n, ...
        'Select a MATLAB process pool with enough workers for the class batch');
    parfor (k = 1:n, workers)
        results{k} = matlab_class(solver,inputs{k});
    end
end
end

function row = matlab_class(solver,args)
previous = maxNumCompThreads(1);
cleanup = onCleanup(@() maxNumCompThreads(previous)); %#ok<NASGU>
row = bm_class_result(solver,args);
end

function s = quote(value)
q = char(39);
s = [q,strrep(value,q,[q,char(34),q,char(34),q]),q];
end
