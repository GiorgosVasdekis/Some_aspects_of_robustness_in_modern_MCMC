function [samples, acc_rate, n_grad, n_viol, n_flips] = mala_transformed(logpost, x0, h, N, A)
% MALA on the push-forward of pi under a heavy-tail-reducing transformation,
% with samples returned in the ORIGINAL coordinates.
%
% A = 'radial'  : radial map  w = log(1+|x|) x/|x|  on the whole state;
%                 inverse x = (e^r - 1) w/r, r = |w|.
% A = index set : coordinate-wise map  w_i = sign(x_i) log(1+|x_i|)  for i in A,
%                 identity on the other coordinates.
%
% MALA in w:  w' = w + h * grad log pi_W(w) + sqrt(2h) * xi.
% logpost : handle, [logp, grad] = logpost(x) in the original coordinates.

    x0 = x0(:);  d = numel(x0);
    radial = ischar(A);
    if radial
        w = log1p(norm(x0)) * x0 / norm(x0);
    else
        w = x0;  w(A) = sign(x0(A)) .* log1p(abs(x0(A)));
    end

    [lp, dr, x] = pushforward(w, logpost, radial, A, d);  n_grad = 1;
    samples = zeros(N, d);  accepted = 0;

    for t = 1:N
        wp = w + h * dr + sqrt(2*h) * randn(d, 1);
        [lpp, drp, xp] = pushforward(wp, logpost, radial, A, d);  n_grad = n_grad + 1;
        log_alpha = lpp - lp - sum((w - wp - h*drp).^2) / (4*h) + sum((wp - w - h*dr).^2) / (4*h);
        if log(rand) < log_alpha
            w = wp;  lp = lpp;  dr = drp;  x = xp;  accepted = accepted + 1;
        end
        samples(t, :) = x';
    end
    acc_rate = accepted / N;  n_viol = 0;  n_flips = NaN;   % (for a common interface with the Zig-Zag)
end

function [lpw, drift, xx] = pushforward(ww, logpost, radial, A, d)
% log density of W at ww, its gradient, and xx = f^{-1}(ww)
    if radial
        r = norm(ww);
        if r == 0
            xx = ww;  logdet = 0;  glogdet = zeros(d, 1);  J = eye(d);
        else
            g  = expm1(r);  gp = exp(r);  u = ww / r;
            xx = (g / r) * ww;
            logdet  = (d - 1) * log(g / r) + r;
            glogdet = ((d - 1) * (gp / g - 1 / r) + 1) * u;
            J = (g / r) * eye(d) + (gp - g / r) * (u * u');
        end
        [lpx, gx] = logpost(xx);
        lpw = lpx + logdet;
        drift = J * gx + glogdet;
    else
        xx = ww;  xx(A) = sign(ww(A)) .* expm1(abs(ww(A)));
        jac = ones(d, 1);  jac(A) = exp(abs(ww(A)));       % dx_i/dw_i
        [lpx, gx] = logpost(xx);
        lpw = lpx + sum(abs(ww(A)));                        % log-Jacobian
        glogdet = zeros(d, 1);  glogdet(A) = sign(ww(A));
        drift = jac .* gx + glogdet;
    end
end
