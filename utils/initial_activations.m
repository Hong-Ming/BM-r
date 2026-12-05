function [u, obj] = initial_activations(pgd, W, b, cost, image, radius, params)
% Construct the entire first factor column, in network layer order.
if ~isempty(params.InitU0)
    u = params.InitU0(:);
elseif isempty(W)
    u = image;
else
    params.Debug = false;
    params.Display = false;
    layers = cell(numel(W)+1,1);
    layers{1} = pgd(W,b,cost,image,radius,params);
    for k = 1:numel(W)
        layers{k+1} = max(W{k}*layers{k}+b{k},0);
    end
    u = vertcat(layers{:});
end
u = full(u);
obj = cost'*u(end-numel(cost)+1:end) + params.Offset;
end
