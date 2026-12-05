function octave_reference(fixture, output)
% Write reference results for test_parity.py using the same MAT fixture.
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(root,fullfile(root,'utils'));
f = load(fixture);
p = struct('UB',f.UB,'LB',f.LB,'InitU0',f.InitU0,'InitV0',f.InitV0, ...
    'Display',false,'StartSearchRank',size(f.InitV0,2)+1);
for key = {'Offset','StartSearchRank','MaxSearchRank','MaxIterations','Seed','WarmStartDuals'}
    if isfield(f,key{1}), p.(key{1}) = f.(key{1}); end
end
if isfield(p,'WarmStartDuals'), p.WarmStartDuals = logical(p.WarmStartDuals); end
out = struct();
args = {f.Weight, f.Bias, f.Cost, f.Image, f.Radius, p};
for name = {'bm_l2','bm_full_l2','bm_linf','bm_full_linf','lp_full_l2','lp_full_linf'}
    solver = str2func(name{1});
    prefix = [name{1},'_'];
    if strncmp(name{1},'bm',2)
        [U,lb,s,h] = solver(args{:});
        out.([prefix,'U']) = U;
        out.([prefix,'lb']) = lb;
        out.([prefix,'ranks']) = cellfun(@(step) step.r,h);
        out.([prefix,'history']) = cellfun(@(step) step.bm,h,'UniformOutput',false);
        fields = fieldnames(s);
        for j = 1:numel(fields)
            out.([prefix,fields{j}]) = s.(fields{j});
        end
    else
        [x,fopt,h] = solver(args{:});
        out.([prefix,'x']) = x;
        out.([prefix,'lp']) = fopt;
        out.([prefix,'history']) = h.lp;
        out.([prefix,'iters']) = h.iter;
        out.([prefix,'status']) = h.status;
    end
end
save(output,'-struct','out','-v7');
end
