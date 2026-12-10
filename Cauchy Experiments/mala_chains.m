function [Z, acc] = mala_chains(lp, gl, x0, h, N, R)
% R independent MALA chains of length N on a one-dimensional target,
% run in parallel (vectorised over chains). Paper convention:
%   z' = z + h * grad log p(z) + sqrt(2h) * xi.
% lp, gl : elementwise handles for log p and its derivative.
% Z (N x R): states after each iteration; acc (1 x R): acceptance rates.
    z = x0 * ones(1, R);
    l = lp(z);  g = gl(z);
    Z = zeros(N, R);  nacc = zeros(1, R);
    for n = 1:N
        zp = z + h * g + sqrt(2*h) * randn(1, R);
        lpp = lp(zp);  gp = gl(zp);
        la = lpp - l - (z - zp - h*gp).^2 / (4*h) + (zp - z - h*g).^2 / (4*h);
        a = log(rand(1, R)) < la;
        z(a) = zp(a);  l(a) = lpp(a);  g(a) = gp(a);
        nacc = nacc + a;
        Z(n, :) = z;
    end
    acc = nacc / N;
end
