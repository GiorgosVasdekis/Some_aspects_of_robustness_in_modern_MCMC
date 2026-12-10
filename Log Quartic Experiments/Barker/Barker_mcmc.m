function [samples, acc_rate] = Barker_mcmc(num_samples, initial_x, h)
% Barker proposal MCMC for pi(x) ∝ exp(-x^4)
%
% Proposal: draw w ~ N(0, 2h); set b = +1 with prob. 1/(1+exp(-w*grad log pi(x))),
% else b = -1; propose y = x + b*w.
%
% FIX (Oct 2026): the sign probability previously used z ~ N(0,1) while the
% move (and the acceptance ratio) used sqrt(2h)*z. These agree only when
% 2h = 1, so for h in {0.1,...,1e-4} the chain did not target pi.
% Also uses a numerically stable log(1+e^a), since |grad| = 256 at x = 4.

    log_pi      = @(x) -x.^4;
    grad_log_pi = @(x) -4 * x.^3;
    log1pexp    = @(a) max(a, 0) + log1p(exp(-abs(a)));   % stable log(1+e^a)

    samples  = zeros(num_samples, 1);
    x        = initial_x;
    accepted = 0;

    for i = 1:num_samples
        w  = sqrt(2*h) * randn;               % increment magnitude, N(0, 2h)
        gx = grad_log_pi(x);

        % b = +1 with probability sigmoid(w*gx), computed stably
        if log(rand) < -log1pexp(-w * gx)
            b = 1;
        else
            b = -1;
        end
        y  = x + b * w;
        gy = grad_log_pi(y);

        log_alpha = log_pi(y) - log_pi(x) ...
                  - log1pexp( b * w * gy) ...
                  + log1pexp(-b * w * gx);

        if log(rand) < log_alpha
            x = y;
            accepted = accepted + 1;
        end
        samples(i) = x;
    end

    acc_rate = accepted / num_samples;
end
