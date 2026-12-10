function [acc, mse, x1, pout] = pmala_box_chains(h, lam, N, X0, R, d)
% R chains of MALA on the Moreau-Yosida-smoothed box-constrained Gaussian
%   pi^lam(x) propto exp( -||x||^2/2 - dist(x, B)^2 / (2 lam) ),  B = [-1,1]^d,
% i.e. the indicator of the box is replaced by its Moreau-Yosida envelope
% (proximal MALA in the sense of Durmus, Moulines and Pereyra, 2018).
% grad log pi^lam(x) = -x - (x - proj_B(x)) / lam, Lipschitz with constant 1 + 1/lam.
% Paper convention: x' = x + h grad log pi^lam(x) + sqrt(2h) xi, Metropolis-
% adjusted with respect to pi^lam. All chains run side by side (one column
% each); X0 is a d x 1 common start or a d x R matrix. No burn-in.
%
% Returns, per chain: acceptance rate; mean squared error of the sample mean
% as an estimate of the target mean (0), averaged over coordinates; the
% trace x1 of the first coordinate of chain 1; and pout, the fraction of
% (coordinate, iteration) pairs lying outside the box (the empirical mass of
% pi^lam outside B).
    if size(X0, 2) == 1, X = repmat(X0(:), 1, R); else, X = X0; end
    proj = @(Z) max(min(Z, 1), -1);
    lp = @(Z) -0.5 * sum(Z.^2, 1) - sum((Z - proj(Z)).^2, 1) / (2*lam);
    gl = @(Z) -Z - (Z - proj(Z)) / lam;
    LP = lp(X);  G = gl(X);
    S = zeros(d, R);  nacc = zeros(1, R);  x1 = zeros(N, 1);  nout = 0;
    s2h = sqrt(2 * h);
    for n = 1:N
        XP  = X + h * G + s2h * randn(d, R);
        LPP = lp(XP);  GP = gl(XP);
        LA  = LPP - LP - sum((X - XP - h*GP).^2, 1) / (4*h) + sum((XP - X - h*G).^2, 1) / (4*h);
        A = log(rand(1, R)) < LA;
        if any(A), X(:, A) = XP(:, A);  LP(A) = LPP(A);  G(:, A) = GP(:, A); end
        nacc = nacc + A;
        S = S + X;
        nout = nout + nnz(abs(X) > 1);
        x1(n) = X(1, 1);
    end
    acc  = nacc / N;
    mse  = mean((S / N).^2, 1);
    pout = nout / (N * d * R);
end
