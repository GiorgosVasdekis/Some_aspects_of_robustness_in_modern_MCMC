function [samples, acc_rate] = MALA_Exploding_boundary(h, n_steps, x0)
% MALA for pi(x) ∝ (1 - x^2)^(-1/2) on (-1,1)
% Convention (as in the paper): y = x + h*grad log pi(x) + sqrt(2h)*xi
%
% log pi(x)      = -0.5*log(1 - x^2)
% grad log pi(x) =  x / (1 - x^2)
%
% FIX (Oct 2026): the gradient at the proposal previously had the wrong
% sign (-y/(1-y^2)), so the reverse proposal density, and therefore the
% acceptance ratio, was incorrect and the chain did not target pi.

    grad_log_pi = @(x) x ./ (1 - x.^2);
    log_pi      = @(x) -0.5 * log(1 - x.^2);

    samples  = zeros(1, n_steps);
    x        = x0;
    accepted = 0;

    for t = 1:n_steps
        gx = grad_log_pi(x);
        y  = x + h * gx + sqrt(2*h) * randn;

        if abs(y) >= 1                 % outside the support: reject
            samples(t) = x;
            continue;
        end

        gy = grad_log_pi(y);           % <-- was -y/(1-y^2)

        log_q_yx = -(y - x - h*gx)^2 / (4*h);   % q(x -> y)
        log_q_xy = -(x - y - h*gy)^2 / (4*h);   % q(y -> x)

        log_alpha = log_pi(y) - log_pi(x) + log_q_xy - log_q_yx;

        if log(rand) < log_alpha
            x = y;
            accepted = accepted + 1;
        end
        samples(t) = x;
    end

    acc_rate = accepted / n_steps;
end
