function [Uopt,lb,fopt,fval] = bm_full_l2(Weight, Bias, Cost, Image, Radius, Params)
% [UOPT, LB, FOPT, FVAL] = BM_FULL_L2(Weight, Bias, Cost, Image, Radius, Params)
% 
% BM_FULL_L2  Use IPOPT to solve (BM-Full-l2), which is a rank-r restricted SDP
%             relaxation of NN verification problem.
% 
% >  [UOPT] = BM_FULL_L2(Weight, Bias, Cost, Image, Radius, Params) yields an
%       local optimal solution to the rank-r Burer Monteiro reformulation of SDP
% 
% >  [UOPT, LB] = BM_FULL_L2(...) also returns the lower bound on pgd.
%           LB = <Cost,u{ell}> + Offset - epsilon_gap - epsilon_feas*||Uopt||^2
% 
% >  [UOPT, LB, FOPT] = BM_FULL_L2(...) also returns the optimal objective value 
%       in the struct array FOPT.
%       FOPT has the following fields:
%       (1) FOPT.pgd         - optimal objective value of PGD.
%       (2) FOPT.bm          - optimal objective value of (BM-Full-l2).
%       (3) FOPT.esilon_gap  - duality gap of (BM-Full-l2).
%       (4) FOPT.esilon_feas - minimum eigenvalue of S(y,z).
% 
% >  [UOPT, LB, FOPT, FVAL] = BM_FULL_L2(...) also store the history of objective
%       values, condition numbers and the number of iterations taken in the
%       struct array FVAL.
%       FVAL has the following fields:
%       (1) FVAL.iter - the number of iterations taken.
%       (2) FVAL.bm   - the history of objective values of rank-r BurerMonteiro reformulation.
%       (3) FVAL.r    - the search rank r.
% 
% See https://arxiv.org/abs/2211.17244 and bm_l2.m for more details.

% Author: Hong-Ming Chiu (hmchiu2@illinois.edu)
% Date:   15 Aug 2023

%--------------------------------------------------------------------------
%                      Input checks and clean
%--------------------------------------------------------------------------
if nargin < 6, Params = struct(); end
[Weight, Bias, Cost, Image, Radius, Params, ell, n] = check_inputs(Weight, Bias, Cost, Image, Radius, Params);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
MaxIterations = 1e3;
if ~isempty(Params.MaxIterations), MaxIterations = Params.MaxIterations; end

% RIEMANNIAN STAIRCASE OPTIONS
StartSearchRank = Params.StartSearchRank;   % Initial search rank for burer-monteiro
MaxSearchRank   = Params.MaxSearchRank;   % Maximum search rank for burer-monteiro

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%--------------------------------------------------------------------------
%                             Definitions
%--------------------------------------------------------------------------
% We partition an optimization variable in R^{nx*r} as variable = [x;vec(V)] 
ni  = numel(Image); % Number of neurons at the input layer
nu = sum(n);             % Number of neurons excluding the input
nx = nu + ni;            % Total number of neurons
img = 1:ni;              % x(img) = [x{1}]
sel = ni+1:nx;           % x(sel) = [x{2}; ...; x{ell}]

% Smat*x = x(sel)
% Wmat*x + bvec = [W{1}x{1}+b{1};...;W{ell-1}x{ell-1}+b{ell-1}]
Imat = sparse(1:ni, img, 1, ni, nx, ni);
Smat = sparse(1:nu, sel, 1, nu, nx, nu);
if ell == 0
    Wmat = sparse(0,nx);
    bvec = zeros(0,1);
else
    blocks = cellfun(@sparse,Weight,'UniformOutput',false);
    Wmat = [blkdiag(blocks{:}), sparse(nu,numel(Cost))];
    bvec = vertcat(Bias{:});
end
LB = [Params.LB(img); max(0,Params.LB(sel))];
UB = [Params.UB(img); max(0,Params.UB(sel))];
assert(all(isfinite(UB(sel))), 'Full BM requires finite upper activation bounds');
Center = (UB+LB)/2; Bound = (UB-LB)/2;
Center = reshape(Center(sel),[],1); Bound = reshape(Bound(sel),[],1);

% Find out neurons that are always inactive
inactive = Params.UB(sel) <= 0;
kep = sel(~inactive);
nk = numel(kep);
Wmat = Wmat(~inactive,:);
Smat = Smat(~inactive,:);
bvec = reshape(bvec(~inactive),[],1);
WmatT = Wmat';

% Define matrices in the following generic problem
%   min  <c,x>
%   s.t. A*x + 0.5*Afun(x*x^T+V*V^T) >= b,
%        B*x + 0.5*Bfun(x*x^T+V*V^T)  = d
c = [sparse(nx-numel(Cost),1); Cost];

A_lin = [Imat; -Imat; Wmat-Smat];
b_lin = [UB(img); -LB(img); -bvec];

A_nonlin = [sparse(1,img,2*Image,1,nx,ni); sparse(1:nu,sel,2*Center,nu,nx,nu)];
b_nonlin = [norm(Image,2)^2-Radius^2; Center.^2-Bound.^2];

A = [-A_lin; A_nonlin];
b = [-b_lin; b_nonlin]; 

B = -diag(sparse(bvec))*Smat;
d = zeros(nk,1);

% -------------------------------------------------------------------------
%                         Objective value 
% -------------------------------------------------------------------------
function [f, df] = myobj(variables)
    f = [];
    if nargout <= 1
        f = c'*variables(1:nx)+Params.Offset;
    end
    if nargout > 1
        df = [c;sparse(nx*(r-1),1)];
    end
end

% -------------------------------------------------------------------------
%                       Nonlinear constraints 
% -------------------------------------------------------------------------
function [g,h,dg,dh] = mycon(variables)
    % g : inequality constraint
    % h : equality constraint
    g = [];
    h = [];
    
    xV   = reshape(variables,nx,r);     % xV = [x,V]
    erri = [xV(img,1)-Image,  xV(img,2:end)];
    erru = [xV(sel,1)-Center, xV(sel,2:end)];
    pre  = [Wmat*xV(:,1)+bvec, Wmat*xV(:,2:end)]; 
    post = xV(kep,:);
    
    % Constraint functions
    if nargout <= 2
        g = [sum(erri(:).^2) - Radius^2; sum(erru.^2,2) - Bound.^2];
        h = sum(post.*(post - pre), 2);
    end
    % Compute gradient
    if nargout > 2
        dg = cell(1,r);
        dh = cell(1,r);
        for jj = 1:r % For each search rank
            dg{jj} = sparse([ones(1,ni),1+(1:nu)],[img,sel],2*[erri(:,jj);erru(:,jj)], nu+1, nx, nx);            

            dpre = -diag(sparse(post(:,jj))) * Wmat;
            dpost = sparse(1:nk, kep, 2*post(:,jj) - pre(:,jj), nk, nx, nk);
            dh{jj} = dpre + dpost;
        end
        dg = cat(2,dg{:})';
        dh = cat(2,dh{:})';
    end
end

% -------------------------------------------------------------------------
%                        Lagragian Hessian
% -------------------------------------------------------------------------
function H = constraint_hessian(lambda)
    % Only need to specify structural non-zero elements of the lower
    % triangle (including diagonal)
    lambda_g = lambda.ineqnonlin;
    lambda_h = lambda.eqnonlin;
    L = diag(sparse(lambda_h));
    
    H = diag(sparse(1,[img,sel,kep],2*[lambda_g(1)*ones(ni,1);lambda_g(2:end);lambda_h],1,nx,nx+nk));
    H(:,kep) = H(:,kep) - WmatT*L;
    H = kron(speye(r), H');
end

% -------------------------------------------------------------------------
%              Lagragian Hessian matrix-vector product
% -------------------------------------------------------------------------
function [Hv] = myhess_mv(~, lambda, variables)
    lambda_g = lambda.ineqnonlin;
    lambda_h = lambda.eqnonlin;
    xV = reshape(variables,nx,r);
    Lg = diag(sparse(1,1:nx,[lambda_g(1)*ones(ni,1);lambda_g(2:end)],1,nx,nx));
    Lh = diag(sparse(lambda_h));
    
    Hv = 2*Lg*xV - WmatT*Lh*xV(kep,:);
    Hv(kep,:) = Hv(kep,:) + Lh*(2*xV(kep,:)-Wmat*xV);
    Hv = Hv(:);
end

% -------------------------------------------------------------------------
% IPOPT callbacks. Only the first factor column enters the linear rows.
function values = mycon_vec(x)
    [g,h] = mycon(x);
    values = [A_f*x; g; h];
end
function J = myjac(x)
    [~,~,dg,dh] = mycon(x);
    J = [A_f; dg'; dh'];
end
function H = myhess(~, ~, multipliers)
    dual.ineqnonlin = multipliers(nglin+(1:ng));
    dual.eqnonlin = reshape(multipliers(nglin+ng+1:end),[],1);
    H = constraint_hessian(dual);
end
function cont = iterfun(iter, objective, varargin)
    history(iter+1) = objective;
    cont = true;
end

%        These are the functions for constructing S(y,z)=[s0,s;s',0.5*S]
% -------------------------------------------------------------------------
function [S] = S_mat(lambda)
    % Form the entire matrix S, the bottom-right block of S(y,z)
    lambda_g = lambda.ineqnonlin;
    lambda_h = lambda.eqnonlin;
    L = diag(sparse(lambda_h));
    
    S = diag(sparse(1,[img,sel,kep],[lambda_g(1)*ones(ni,1);lambda_g(2:end);lambda_h],1,nx,nx+nk));
    S(:,kep) = S(:,kep) - WmatT*L;
    S = S + S';
end
function [Sv] = S_mv(lambda, v)
    % Matrix-vector product between S and v
    lambda_g = lambda.ineqnonlin;
    lambda_h = lambda.eqnonlin;
    lambda_g = [lambda_g(1)*ones(ni,1);lambda_g(2:end)];
    
    Sv = 2*lambda_g.*v - WmatT*(lambda_h.*v(kep,:));
    Sv(kep,:) = Sv(kep,:) + lambda_h.*(2*v(kep,:)-Wmat*v);
end
function Sv = Syz_mv(v)
    % Matrix-vector product between S(y,z) and v
    Sv = zeros(nx+1,1);
    Sv(1) = s0*v(1)+s'*v(2:end);
    Sv(2:end) = v(1)*s + 0.5*S_mv(lambda,v(2:end));
end

% Debug Gradient
if Params.Debug; r = 2; debug_grad(); end

%--------------------------------------------------------------------------
%                       SOLVE USING IPOPT
%--------------------------------------------------------------------------
% Initialization
if ~isempty(Params.Seed), rng(Params.Seed); end
[u0,fopt.pgd] = initial_activations(@pgd_l2,Weight,Bias,Cost,Image,Radius,Params);
V0 = Params.InitV0;
if isempty(V0), V0 = 1e-10*randn(nx,StartSearchRank-1); end
uV0 = [u0; V0(:)];
fval = {};
Gpattern = [sparse(1,img,1,1,nx); sparse(1:nu,sel,1,nu,nx)];
ng = size(Gpattern,1);
nglin = numel(b_lin);
nr = size(Wmat,1);
opts.cl = [-inf(nglin+ng,1); zeros(nr,1)];
opts.cu = [b_lin; zeros(ng+nr,1)];
opts.ipopt = ipopt_default_options(MaxIterations,Params.Display,Params.IpoptOptions);
for r = StartSearchRank:MaxSearchRank
    if r == StartSearchRank+1
        fields = fieldnames(Params.LiftIpoptOptions);
        for j = 1:numel(fields)
            opts.ipopt.(fields{j}) = Params.LiftIpoptOptions.(fields{j});
        end
    end
    A_f = [A_lin,sparse(nglin,nx*(r-1))];
    Jblock = [Gpattern; spones(Wmat)+Smat];
    Jpattern = [spones(A_f); repmat(Jblock,1,r)];
    Hblock = speye(nx);
    Hblock(kep,:) = Hblock(kep,:) + spones(Wmat);
    Hpattern = kron(speye(r),Hblock);
    funcs.objective = @myobj;
    gradient = [full(c);zeros(nx*(r-1),1)];
    funcs.gradient = @(x) gradient;
    funcs.constraints = @mycon_vec;
    funcs.jacobian = @myjac;
    funcs.jacobianstructure = @() Jpattern;
    funcs.hessian = @myhess;
    funcs.hessianstructure = @() Hpattern;
    funcs.iterfunc = @iterfun;
    history = [];
    [uVopt,info] = ipopt(uV0,funcs,opts);
    fopt.bm = myobj(uVopt);
    fopt.status = info.status;
    fopt.iters = max(0,numel(history)-1);
    fval{end+1} = struct('iter',fopt.iters,'bm',history,'r',r);
    lambda.ineqlin = info.lambda(1:nglin);
    lambda.ineqnonlin = info.lambda(nglin+(1:ng));
    lambda.eqnonlin = reshape(info.lambda(nglin+ng+1:end),[],1);
    uVopt = reshape(uVopt,nx,r);
    u = uVopt(:,1);
    V = uVopt(:,2:end);
    y = [lambda.ineqlin;lambda.ineqnonlin;];
    z = -lambda.eqnonlin;
    
    % Get slack matrix S(y,z) = [s0,s';s,0.5*S]
    % Since we are only interested in finding the smallest eigenvalue and the
    % corresponding eigenvector using the MATLAB internal function eigs(), we
    % do not have to form the entire S(y,z). All we need is an efficient 
    % implementation of the matrix-vector product S(y,z)*v.
    s  = 0.5*(c - A'*y - B'*z);
    s0 = -s'*u;
    eigflag = 1;
    if nx+1 >= 3
        eigs_opts = struct('issym',true,'maxit',1000);
        try
            [eigvec,eigval,eigflag] = eigs(@Syz_mv,nx+1,1,'sa',eigs_opts);
        catch
            eigflag = 1;
        end
    end
    if eigflag
        % Sometimes eigs() does not converge. In this case, we have to form the  
        % entire S(y,z) and use eig().
        Syz = full([s0,s';s,0.5*S_mat(lambda)]);
        [eigvec, eigval] = eig(Syz,'vector');
        [eigval, edx] = min(eigval);
        eigvec = eigvec(:,edx);
    end
    
    % Calculate lower bound
    epsilon_gap  = abs(c'*u - b(isfinite(b))'*y(isfinite(b)) - d'*z + s0);
    epsilon_feas = max(0,-eigval);
    lb = Params.Offset + c'*u - epsilon_gap - epsilon_feas*(1+sum(uVopt(:).^2));
    
    % Store outputs
    Uopt = [1,zeros(1,r-1);uVopt];
    fopt.epsilon_gap = epsilon_gap;
    fopt.epsilon_feas = epsilon_feas;
    
    % Check KKT conditions and report objective value and lower bound
    if Params.Display
        ineqcon = [A_lin*u-b_lin;mycon(uVopt)]; % ineqcon <= 0
        [~,eqcon] = mycon(uVopt);               % eqcon = 0
        fprintf('\n<strong>KKT Conditions Check</strong>\n');
        maxerr_u  = max(abs(s + 0.5*S_mv(lambda, u)));
        maxerr_V  = max(max(abs(0.5*S_mv(lambda, V))));
        finite = isfinite(ineqcon);
        maxerr_y  = max(abs(ineqcon(finite).*y(finite)));
        maxerr_z  = max(abs(eqcon));
        fprintf('max{|dL(u,V,y,z)/du|}:  %7.5e\n', maxerr_u);
        fprintf('max{|dL(u,V,y,z)/dV|}:  %7.5e\n', maxerr_V);
        fprintf('max{|dL(u,V,y,z)/dz|}:  %7.5e\n', maxerr_z);
        fprintf('max{|ineqcon.*y|}: %7.5e\n', maxerr_y);
        fprintf('numel(ineqcon > 0): %d\n', sum(ineqcon > 1e-6));
        fprintf('numel(y < 0): %d\n', sum(y < -1e-6));
    
        fprintf('\n<strong>Objective value and lower bound</strong>\n');
        fprintf('Obj (PGD)        : % 10.8f\n', fopt.pgd);
        fprintf('Obj (BM)         : % 10.8f\n', fopt.bm);
        fprintf('||x{1}-Image||_2 : % 10.8f\n', norm(u(img)-Image,2));
        fprintf('Radius           : % 10.8f\n', Radius);
        fprintf('epsilon_feas     : % 8.6e\n',  fopt.epsilon_feas);
        fprintf('epsilon_gap      : % 8.6e\n',  fopt.epsilon_gap);
        fprintf('lb               : % 10.8f\n', lb);
        fprintf('\n')
    end
        
    % Escape saddle point
    if epsilon_feas > 1e-6
        escape_dir = eigvec(1)*u + eigvec(2:end);  % compute escape direction
        uV0 = [uVopt(:); 0.01*escape_dir];         % increase search rank
        if Params.WarmStartDuals
            opts.ipopt.warm_start_init_point = 'yes';
            opts.lambda = info.lambda;
            opts.zl = [info.zl;zeros(nx,1)];
            opts.zu = [info.zu;zeros(nx,1)];
        end
    else
        break;
    end
end

%--------------------------------------------------------------------------
%                             Debug Functions
%--------------------------------------------------------------------------
function debug_grad()
seed = rng;
DEBUG_TESTS = 100;     % How many random tests?
FD_SIZE     = 1e-6;    % Perturbation size
fprintf('\n<strong>(DEBUG MESSAGE) Gradient Check (%d trials)</strong>\n', DEBUG_TESTS);
numvar = nx*r;
maxerr_obj = 0;
maxerr_ineq = 0;
maxerr_eq = 0;
maxerr_hess = 0;
maxerr_hessmv = 0;
for trial = 1:DEBUG_TESTS
    x1  = randn(numvar,1);
    dir = randn(numvar,1);
    t   = FD_SIZE;

    % objective
    f0  =  myobj(x1-t*dir);
    f2  =  myobj(x1+t*dir);
    [~,df0]  =  myobj(x1-t*dir);
    [~,df1]  =  myobj(x1);
    [~,df2]  =  myobj(x1+t*dir);
    err_obj  =  ((f2 - f0)/(2*t) - df1'*dir) / max(1,norm(df1'*dir));
    maxerr_obj = max(norm(err_obj), maxerr_obj);

    % constraints inequality
    [g0,~]  =  mycon(x1-t*dir);
    [g2,~]  =  mycon(x1+t*dir);
    [~,~,dg0,~]  =  mycon(x1-t*dir);
    [~,~,dg1,~]  =  mycon(x1);
    [~,~,dg2,~]  =  mycon(x1+t*dir);
    err_ineq     =  ((g2 - g0)/(2*t) - dg1'*dir) / max(1,norm(dg1'*dir));
    maxerr_ineq  = max(norm(err_ineq), maxerr_ineq);

    % constraints equality
    [~,h0]  =  mycon(x1-t*dir);
    [~,h2]  =  mycon(x1+t*dir);
    [~,~,~,dh0]  =  mycon(x1-t*dir);
    [~,~,~,dh1]  =  mycon(x1);
    [~,~,~,dh2]  =  mycon(x1+t*dir);
    err_eq     =  ((h2 - h0)/(2*t) - dh1'*dir) / max(1,norm(dh1'*dir));
    maxerr_eq  = max(norm(err_eq), maxerr_eq);

    % Hessian
    lam  = abs(randn(numel(g0)+numel(h0),1));
    lam_struct.ineqnonlin = lam(1:numel(g0));
    lam_struct.eqnonlin = lam(numel(g0)+1:end);
    H0 = constraint_hessian(lam_struct);
    d2f1_d = (H0+H0'-diag(diag(H0)))*dir;
    dgh2 = [dg2,dh2]; dgh0 = [dg0,dh0];
    tmp = ((df2 + dgh2*lam) - (df0 + dgh0*lam))/(2*t);
    err_hess = (tmp - d2f1_d) / max(1,norm(d2f1_d));
    err_hessmv = (d2f1_d - myhess_mv(x1,lam_struct,dir)) / max(1,norm(d2f1_d));
    maxerr_hess = max(norm(err_hess), maxerr_hess);
    maxerr_hessmv = max(norm(err_hessmv), maxerr_hessmv);
end

fprintf('Max objective gradient rel err:   %g\n', maxerr_obj');
fprintf('Max ineq constr gradient rel err: %g\n', maxerr_ineq');
fprintf('Max eq constr gradient rel err:   %g\n', maxerr_eq');
fprintf('Max Lagrangian Hessian rel err:   %g\n', maxerr_hess');
fprintf('Max Hessian mvprod rel err:       %g\n', maxerr_hessmv'); 
rng(seed)
end
end

