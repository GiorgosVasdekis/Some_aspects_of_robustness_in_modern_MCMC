function [samples, acc_rate, n_grad, n_viol, n_flips] = mala_sampler(logpost, x0, h, N)
% MALA:  x' = x + h * grad log pi(x) + sqrt(2h) * xi   (paper convention)
%
% logpost : handle, [logp, grad] = logpost(x)
% Returns samples (N x d), acceptance rate, number of gradient evaluations.

    x = x0(:);  d = numel(x);
    [lp, g] = logpost(x);  n_grad = 1;
    samples = zeros(N, d);  accepted = 0;

    for t = 1:N
        xp = x + h * g + sqrt(2*h) * randn(d, 1);
        [lpp, gp] = logpost(xp);  n_grad = n_grad + 1;
        log_alpha = lpp - lp - sum((x - xp - h*gp).^2) / (4*h) + sum((xp - x - h*g).^2) / (4*h);
        if log(rand) < log_alpha
            x = xp;  lp = lpp;  g = gp;  accepted = accepted + 1;
        end
        samples(t, :) = x';
    end
    acc_rate = accepted / N;  n_viol = 0;  n_flips = NaN;   % (for a common interface with the Zig-Zag)
end
