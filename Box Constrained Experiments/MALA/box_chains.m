function [acc, mse, x1] = box_chains(h, N, X0, R, d)
% R independent MALA chains of length N on the Gaussian N(0, I_d) restricted
% to the box [-1,1]^d, run side by side (one column each). No burn-in.
% X0: a d x 1 vector (common start) or a d x R matrix (one start per chain).
%   x' = x - h * x + sqrt(2h) * xi;  a proposal outside the box is rejected.
% Returns, per chain: the acceptance rate, the mean squared error of the
% sample mean as an estimate of the target mean (0), averaged over the d
% coordinates; and x1, the trace of the first coordinate of the first chain.
    if size(X0, 2) == 1, X = repmat(X0(:), 1, R); else, X = X0; end
    LP = -0.5 * sum(X.^2, 1);
    S = zeros(d, R);  nacc = zeros(1, R);  x1 = zeros(N, 1);
    s2h = sqrt(2 * h);
    for n = 1:N
        XP  = (1 - h) * X + s2h * randn(d, R);
        inb = all(abs(XP) <= 1, 1);                        % proposals inside the box
        LPP = -0.5 * sum(XP.^2, 1);
        LA  = LPP - LP - sum((X - (1-h)*XP).^2, 1) / (4*h) + sum((XP - (1-h)*X).^2, 1) / (4*h);
        A = inb & (log(rand(1, R)) < LA);
        if any(A), X(:, A) = XP(:, A);  LP(A) = LPP(A); end
        nacc = nacc + A;
        S = S + X;
        x1(n) = X(1, 1);
    end
    acc = nacc / N;
    mse = mean((S / N).^2, 1);
end
