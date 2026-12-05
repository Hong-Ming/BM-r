function result = bench_paper(norm_name, mode, model, radius, max_images, opts)
% Run one paper setting on the first max_images correctly classified images.
% result = bench_paper('l2','bm','ADV-MNIST',1.0,10)
% Optional opts fields: Seed, PgdProtocol, NoEarlyStop, WarmStartDuals, IpoptOptions.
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
if ~isfield(opts,'NoEarlyStop'), opts.NoEarlyStop = false; end
if ~isfield(opts,'WarmStartDuals'), opts.WarmStartDuals = false; end
if ~isfield(opts,'IpoptOptions'), opts.IpoptOptions = struct(); end
root = fileparts(mfilename('fullpath'));
addpath(fullfile(root,'MNIST'),fullfile(root,'utils'));
if any(strcmp(model,{'ADV','LPD','NOR'})), model = [model,'-MNIST']; end
[W,b] = load_model(model);
[X,y] = load_dataset(W,b);
n = min(max_images,numel(y));
pgd = str2func(['pgd_',norm_name]);
get_bound = str2func(['get_bound_',norm_name]);
if ~strcmp(mode,'pgd'), solver = str2func([mode,'_',norm_name]); end

result = struct('model',model,'norm',norm_name,'mode',mode,'radius',radius, ...
                'pgd_protocol',opts.PgdProtocol,'seed',opts.Seed,'robust',0,'unknown',0,'not_robust',0);
start = tic;
for i = 1:n
    image_start = tic;
    rows = repmat(struct('certify',0,'target',0,'pgd',NaN,'bm',[], ...
        'lb',[],'ranks',[],'iters',[],'total_iters',0,'epsilon_feas',[],'epsilon_gap',[], ...
        'status',[]),1,9);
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
        p.IpoptOptions = opts.IpoptOptions;
        p.WarmStartDuals = opts.WarmStartDuals;
        inputs{j} = {w,bias,c,x,radius,p};
    end
    assert(all(isfinite([rows.pgd])), 'Nonfinite PGD margin');
    status = 'unknown';
    if min([rows.pgd]) < 0
        status = 'not_robust';
    elseif ~strcmp(mode,'pgd')
        use_full = strcmp(mode,'bm_full');
        if use_full
            bound_params = struct('IpoptOptions',opts.IpoptOptions,'Seed',opts.Seed+9*(i-1)+1);
            [ub,lb] = get_bound(w,bias,x,radius,false,bound_params);
        end
        status = 'robust';
        for j = 1:9
            args = inputs{j};
            if use_full
                args{6}.UB = ub;
                args{6}.LB = lb;
            end
            [~,lower,f,h] = solver(args{:});
            rows(j).lb = lower;
            rows(j).bm = f.bm;
            rows(j).status = f.status;
            rows(j).ranks = cellfun(@(entry) entry.r,h);
            rows(j).iters = cellfun(@(entry) entry.iter,h);
            rows(j).total_iters = sum(rows(j).iters);
            rows(j).epsilon_feas = f.epsilon_feas;
            rows(j).epsilon_gap = f.epsilon_gap;
            if ~any(f.status == [0,1]) || ~all(isfinite([lower,f.bm,f.epsilon_feas,f.epsilon_gap])) || lower <= 0
                status = 'unknown';
                if ~opts.NoEarlyStop, break; end
            end
        end
    end
    result.(status) = result.(status)+1;
    result.images(i) = struct('image_id',i-1,'label',y(i),'status',status, ...
                              'wall_s',toc(image_start),'classes',rows);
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
