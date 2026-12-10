function [samples, accept_rate] = MALA_2d_truncated(N, h, x0)
    % MALA for 2D Truncated Normal(0, 2) on [-1,1]^2
    % x' = x + h * grad + sqrt(2h) * N(0, I)

    if size(x0, 1) ~= 2
        error('x0 must be a 2x1 column vector');
    end

    samples = zeros(N, 2);
    x = x0(:);
    accepted = 0;

    grad_log_pi = @(x) -0.5 * x;
    log_pi = @(x) -0.25 * sum(x.^2);

    for i = 1:N
        grad = grad_log_pi(x);
        noise = randn(2, 1);
        x_prop = x + h * grad + sqrt(2*h) * noise;

        if all(abs(x_prop) <= 1)
            log_pi_x = log_pi(x);
            log_pi_xprop = log_pi(x_prop);

            grad_prop = grad_log_pi(x_prop);
            mu_fwd = x + h * grad;
            mu_bwd = x_prop + h * grad_prop;

            log_q_fwd = -1 / (4*h) * sum((x_prop - mu_fwd).^2);
            log_q_bwd = -1 / (4*h) * sum((x - mu_bwd).^2);

            log_alpha = log_pi_xprop - log_pi_x + log_q_bwd - log_q_fwd;
            alpha = min(1, exp(log_alpha));

            if rand < alpha
                x = x_prop;
                accepted = accepted + 1;
            end
        end

        samples(i, :) = x';
    end

    accept_rate = 100 * accepted / N;
end

