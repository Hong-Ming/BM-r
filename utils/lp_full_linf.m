function [xopt,fopt,fval] = lp_full_linf(Weight, Bias, Cost, Image, Radius, Params)
% [XOPT, FOPT, FVAL] = LP_FULL_LINF(Weight, Bias, Cost, Image, Radius, Params)
% 
% LP_FULL_LINF  Use IPOPT to solve the the following linear program proposed
%               by Salman 2020
% 
%          min  <Cost, x{ell}> + Offset
%          s.t. LB{1} <= x{1} <= UB{1},
%               ||x{1} - Image||_inf <= Radius,
%               x{k+1} >= W{k}*x{k} + b{k}, x{k+1} >= 0,
%               x{k+1} <= (UB{k}/(UB{k}-LB{k})) * (W{k}*x{k}+b{k}-LB{k})
% 
% >  [XOPT] = LP_FULL_LINF(Weight, Bias, Cost, Image, Radius, Params) yields the
%       optimal solution to the above linear program
%           
%       Inputs
%           Weight - a cell array contains the weights of a neural network.
%           Bias   - a cell array contains the biases of a neural network.
%           Cost   - a column vector in the objective.
%           Image  - original input image.
%           Radius - attack radius.
%           Params - a structure array with the following fields
%           (1) Params.Offset  - (default to 0) offset of the objective value.
%           (2) Params.UB      - (default to inf) upper bound of x{k} for all k.
%           (3) Params.LB      - (default to -inf) lower bound of x{k} for all k.
%           (4) Params.Debug   - (default to false) whether to enter debug mode
%           (5) Params.Display - (default to true) whether to display info
%       Outputs
%           XOPT - the local optimal of x.
% 
% >  [XOPT, FOPT] = LP_FULL_LINF(...) also returns the optimal objective value.
% 
% >  [UOPT, FOPT, FVAL] = LP_FULL_LINF(...) also store the history of objective
%       values in the struct array FVAL. 
%       FVAL has the following fields:
%       (1) FVAL.lp   - the history of objective values of the linear program.
%       (2) FVAL.iter - the number of iterations taken.

% Author: Hong-Ming Chiu (hmchiu2@illinois.edu)
% Date:   15 Aug 2023

%--------------------------------------------------------------------------
%                      Input checks and clean
%--------------------------------------------------------------------------
if nargin < 6, Params = struct(); end
[Weight, Bias, Cost, Image, Radius, Params, ell, n] = check_inputs(Weight, Bias, Cost, Image, Radius, Params);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
MaxIterations = 1e4;
if ~isempty(Params.MaxIterations), MaxIterations = Params.MaxIterations; end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%--------------------------------------------------------------------------
%                             Definitions
%--------------------------------------------------------------------------
% We partition an optimization variable in R^{nx*r} as variable = [x;vec(V)] 
% no is the number of neurons at the output layer
ni = numel(Image);       % ni is the number of neurons at the input layer
nu = sum(n);             % Number of neurons excluding the input
nx = nu + ni;            % Total number of neurons
if ell == 0
    no = numel(Cost);
else
    no = n(ell);
end
img = 1:ni;           % x(img) = [x{1}]
sel = ni+1:nx;        % x(sel) = [x{2}; ...; x{ell}]

% Smat*x = x(sel)
% Wmat*x + bvec = [W{1}x{1}+b{1};...;W{ell-1}x{ell-1}+b{ell-1}]
Imat = sparse(img,img,1,ni,nx,ni);
Smat = sparse(1:nu, sel, 1, nu, nx, nu);
if ell == 0
    Wmat = sparse(0,nx);
    bvec = zeros(0,1);
else
    blocks = cellfun(@sparse,Weight,'UniformOutput',false);
    Wmat = [blkdiag(blocks{:}), sparse(nu,no)];
    bvec = vertcat(Bias{:});
end
LB = Params.LB; UB = Params.UB;

% Find out neurons that are always active or inactive
active = LB(sel) >= 0;
inactive = UB(sel) <= 0;
keep_sel = ~active & ~inactive;
uncertain = sel(keep_sel);
assert(all(isfinite(UB(uncertain))) && all(isfinite(LB(uncertain))), ...
    'Full LP requires finite preactivation bounds for uncertain neurons');
sigma = zeros(nu,1);
sigma(keep_sel) = UB(uncertain)./(UB(uncertain)-LB(uncertain));

% Define matrices in the following generic problem
%   min  <c,x>
%   s.t. A*x <= b,
%        B*x =  d
c = [sparse(nx-no,1); Cost];

A_lin = [-Imat; Imat; Wmat-Smat; -Smat; Smat-diag(sparse(sigma))*Wmat];
b_lin = [-max(LB(img),Image-Radius); min(UB(img),Image+Radius); -bvec; zeros(nu,1); sigma.*(bvec-LB(sel))];
A_lin = A_lin([true(2*ni,1);keep_sel;keep_sel;keep_sel],:);
b_lin = b_lin([true(2*ni,1);keep_sel;keep_sel;keep_sel]);

B_lin = [Smat-Wmat; Smat];
d_lin = [bvec; zeros(nu,1)];
B_lin = B_lin([active;inactive],:);
d_lin = d_lin([active;inactive]);

% -------------------------------------------------------------------------
% IPOPT constraint rows: linear inequalities, linear equalities, then ball.
[x0,pgdobj] = initial_activations(@pgd_linf,Weight,Bias,Cost,Image,Radius,Params);
linear = [A_lin; B_lin];
opts.cl = [-inf(numel(b_lin),1); d_lin];
opts.cu = [b_lin; d_lin];
extra = Params.IpoptOptions;
for key = {'jac_c_constant','jac_d_constant','hessian_constant'}
    if ~isfield(extra,key{1}), extra.(key{1}) = 'yes'; end
end
opts.ipopt = ipopt_default_options(MaxIterations,Params.Display,extra);
funcs.objective = @(x) c'*x+Params.Offset;
funcs.gradient = @(x) full(c);
funcs.constraints = @(x) linear*x;
funcs.jacobian = @(x) linear;
funcs.jacobianstructure = @() spones(linear);
funcs.hessian = @(x,sigma,lam) sparse(nx,nx);
funcs.hessianstructure = @() sparse(nx,nx);
funcs.iterfunc = @iterfun;
history = [];
[xopt,info] = ipopt(x0,funcs,opts);
fopt = funcs.objective(xopt);
fval = struct('lp',history,'iter',max(0,numel(history)-1),'status',info.status);
function cont = iterfun(iter, objective, varargin)
    history(iter+1) = objective;
    cont = true;
end

if Params.Display
    % Report final cost and violations
    fprintf('\n<strong>Objective value and lower bound:</strong>\n')
    fprintf('Obj (PGD)          : % 17.13f\n', pgdobj);
    fprintf('Obj (LP)           : % 17.13f\n', fopt);
    fprintf('||x{1}-Image||_inf : % 17.13f\n', norm(xopt(img)-Image,inf));
    fprintf('Radius             : % 17.13f\n', Radius);
    fprintf('\n')
end

end

