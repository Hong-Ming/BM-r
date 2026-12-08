function result = bench_paper(norm_name, mode, model, radius, max_images, opts)
% Run one paper setting on the first max_images correctly classified images.
% result = bench_paper('l2','bm','ADV-MNIST',1.0,10)
% ClassWorkers defaults to 9. Set it to 1 for serial execution.
% SkipAttacked defaults to true. NoEarlyStop defaults to true (finish all targets).
% FallbackPreset optionally retries a stalled staircase from the same initial factor.
% Result image_id and target use Python's zero-based numbering.
if nargin < 5, max_images = 1000; end
if nargin < 6, opts = struct(); end
assert(any(strcmp(norm_name,{'l2','linf'})), 'Expected l2 or linf');
assert(any(strcmp(mode,{'pgd','bm','bm_full'})), 'Expected pgd, bm or bm_full');
assert(isscalar(max_images) && isfinite(max_images) && max_images >= 1 && fix(max_images) == max_images);
if ~isfield(opts,'PgdProtocol')
    opts.PgdProtocol = 'repository';
    if strcmp(mode,'pgd'), opts.PgdProtocol = 'fast'; end
end
assert(any(strcmp(opts.PgdProtocol,{'repository','fast'})), 'Unknown PGD protocol');
if ~isfield(opts,'Seed'), opts.Seed = 0; end
if ~isfield(opts,'NoEarlyStop'), opts.NoEarlyStop = true; end
if ~isfield(opts,'WarmStartDuals'), opts.WarmStartDuals = false; end
if ~isfield(opts,'IpoptOptions'), opts.IpoptOptions = struct(); end
if ~isfield(opts,'SkipAttacked'), opts.SkipAttacked = true; end
if ~isfield(opts,'ClassWorkers'), opts.ClassWorkers = 9; end
if ~isfield(opts,'Certify'), opts.Certify = 1:9; end
if ~isfield(opts,'FirstImage'), opts.FirstImage = 0; end
if ~isfield(opts,'FallbackPreset'), opts.FallbackPreset = ''; end
if ~isfield(opts,'Preset'), opts.Preset = 'default'; end
if ~isfield(opts,'LiftIpoptOptions'), opts.LiftIpoptOptions = struct(); end
assert(isscalar(opts.ClassWorkers) && ismember(opts.ClassWorkers,1:9));
assert(isscalar(opts.FirstImage) && opts.FirstImage >= 0 && fix(opts.FirstImage)==opts.FirstImage);
assert(isvector(opts.Certify) && ~isempty(opts.Certify) && all(ismember(opts.Certify,1:9)) ...
    && numel(unique(opts.Certify))==numel(opts.Certify));
root = fileparts(mfilename('fullpath'));
addpath(fullfile(root,'MNIST'),fullfile(root,'utils'));
[overrides,warm] = bm_preset(opts.Preset);
fields = fieldnames(overrides);
for k = 1:numel(fields)
    name = fields{k};
    if ~isfield(opts.IpoptOptions,name), opts.IpoptOptions.(name) = overrides.(name); end
end
opts.WarmStartDuals = opts.WarmStartDuals || warm;
if ~isempty(opts.FallbackPreset), bm_preset(opts.FallbackPreset); end
if any(strcmp(model,{'ADV','LPD','NOR'})), model = [model,'-MNIST']; end
[W,b] = load_model(model);
[X,y] = load_dataset(W,b);
n = min(max_images,numel(y)-opts.FirstImage);
assert(n>0,'FirstImage outside correctly classified subset');
pgd = str2func(['pgd_',norm_name]);
get_bound = str2func(['get_bound_',norm_name]);
if ~strcmp(mode,'pgd'), solver = [mode,'_',norm_name]; end

result = struct('options',opts,'model',model,'norm',norm_name,'mode',mode,'radius',radius, ...
                'pgd_protocol',opts.PgdProtocol,'seed',opts.Seed,'robust',0,'unknown',0,'not_robust',0);
start = tic;
for index = 1:n
    i = index + opts.FirstImage;
    image_start = tic;
    rows = repmat(struct('certify',0,'target',0,'pgd',NaN,'bm',[], ...
        'lb',[],'ranks',[],'iters',[],'total_iters',0,'epsilon_feas',[],'epsilon_gap',[], ...
        'status',[],'wall_s',[],'fallback_preset',opts.FallbackPreset,'fallback_ran',false, ...
        'selected_attempt',[],'attempts',{{}}),1,9);
    inputs = cell(1,9);
    for j = 1:9
        [w,bias,c,x,p] = get_arguments(W,b,X,y,i,j);
        p.Display = false;
        p.Seed = opts.Seed + 9*(i-1) + j;
        if strcmp(opts.PgdProtocol,'fast')
            [best,rows(j).pgd] = fast_pgd(w,bias,c,x,radius,p,norm_name);
        else
            [best,rows(j).pgd] = pgd(w,bias,c,x,radius,p);
        end
        rows(j).certify = j;
        rows(j).target = mod(y(i)+j,10);
        layers = cell(numel(w)+1,1);
        layers{1} = best;
        for k = 1:numel(w)
            layers{k+1} = max(w{k}*layers{k}+bias{k},0);
        end
        p.InitU0 = vertcat(layers{:});
        p.FallbackPreset = opts.FallbackPreset;
        p.IpoptOptions = opts.IpoptOptions;
        p.LiftIpoptOptions = opts.LiftIpoptOptions;
        p.WarmStartDuals = opts.WarmStartDuals;
        inputs{j} = {w,bias,c,x,radius,p};
    end
    pgd_wall_s = toc(image_start);
    assert(all(isfinite([rows.pgd])), 'Nonfinite PGD margin');
    attacked = min([rows.pgd]) < 0;
    status = 'unknown';
    if attacked, status = 'not_robust'; end
    if ~strcmp(mode,'pgd') && ~(attacked && opts.SkipAttacked)
        if strcmp(mode,'bm_full')
            bound_params = struct('IpoptOptions',opts.IpoptOptions,'Seed',opts.Seed+9*(i-1)+1);
            [ub,lb] = get_bound(w,bias,x,radius,false,bound_params);
            for j = opts.Certify(:)'
                inputs{j}{6}.UB = ub;
                inputs{j}{6}.LB = lb;
            end
        end
        certified = numel(opts.Certify)==9;
        for first = 1:opts.ClassWorkers:numel(opts.Certify)
            ids = opts.Certify(first:min(first+opts.ClassWorkers-1,numel(opts.Certify)));
            batch = bm_class_batch(solver,inputs(ids),opts.ClassWorkers);
            failed = false;
            for k = 1:numel(ids)
                row = batch{k};
                fields = fieldnames(row);
                for f = 1:numel(fields)
                    rows(ids(k)).(fields{f}) = row.(fields{f});
                end
                failed = failed || ~any(row.status == [0 1]) || row.lb <= 0 ...
                    || ~all(isfinite([row.lb,row.bm,row.epsilon_feas,row.epsilon_gap]));
            end
            if failed
                certified = false;
                if ~opts.NoEarlyStop, break; end
            end
        end
        if certified && ~attacked, status = 'robust'; end
    end
    result.(status) = result.(status)+1;
    result.images(index) = struct('image_id',i-1,'label',y(i),'status',status, ...
                              'pgd_wall_s',pgd_wall_s,'wall_s',toc(image_start),'classes',rows);
end
result.wall_s = toc(start);
result.mean_wall_s = mean([result.images.wall_s]);
result.pgd_ub = n-result.not_robust;
fprintf('%s %s rho=%g  images=%d  PGD UB=%d  robust=%d  unknown=%d  mean wall=%.3fs\n', ...
        model,norm_name,radius,n,result.pgd_ub,result.robust,result.unknown,result.mean_wall_s);
end

function [best,margin] = fast_pgd(w,b,c,image,radius,p,norm_name)
rng(p.Seed);
linf = strcmp(norm_name,'linf');
lo = zeros(size(image));
hi = ones(size(image));
if linf
    lo = max(lo,image-radius);
    hi = min(hi,image+radius);
end
x = project(image+randn(size(image)));
margin = inf;
best = x;
% Evaluate the initial point for its gradient, then evaluate all 40 updates.
for iteration = 0:40
    a = x;
    masks = cell(size(w));
    for k = 1:numel(w)
        a = max(w{k}*a+b{k},0);
        masks{k} = a>0;
    end
    value = c'*a + p.Offset;
    if iteration > 0 && value < margin
        margin = value;
        best = x;
    end
    if iteration == 40, break; end
    g = c;
    for k = numel(w):-1:1
        g = w{k}'*(g.*masks{k});
    end
    if linf
        g = sign(g);
    else
        g = g/max(norm(g),realmin);
    end
    x = project(x-(radius/8)*g);
end
    function projected = project(point)
        projected = min(max(point,lo),hi);
        if ~linf && norm(projected-image)>radius
            projected = image + (projected-image)*(radius/norm(projected-image));
        end
    end
end
