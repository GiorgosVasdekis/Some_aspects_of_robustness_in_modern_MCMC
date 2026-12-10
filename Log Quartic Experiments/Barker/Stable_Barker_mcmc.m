function samples = Stable_Barker_mcmc(num_samples, initial_x, h)
% BARKER_MCMC Implements the Barker proposal for MCMC sampling with numerical stability.
%
%   samples = BARKER_MCMC(num_samples, initial_x, h) generates
%   'num_samples' from the target distribution f(x) = 1/pi * (1-x^2)^(-1/2)
%   on (-1,1) using the Barker proposal with step size h.
%
%   Arguments:
%     num_samples: Number of samples to generate.
%     initial_x: Starting point for the Markov chain (must be in (-1,1)).
%     h: Step-size (controls proposal scale)
%
%   Returns:
%     samples: A vector of generated samples.

    % Small epsilon to avoid boundary issues
    eps_bound = 1e-12;

    if initial_x <= -1 + eps_bound || initial_x >= 1 - eps_bound
        error('initial_x must be within (-1, 1), away from boundaries.');
    end

    samples = zeros(num_samples, 1);
    current_x = initial_x;

    % Safe log(1 + exp(x)) to avoid overflow
    % Use: log(1 + exp(x)) = max(0,x) + log(1 + exp(-abs(x)))
    log1pexp = @(x) max(0,x) + log1p(exp(-abs(x)));

    % Log-target density with clamping
    log_target_density = @(x) -0.5 * log(max(1 - x.^2, eps_bound));

    % Gradient of log-target density with clamping
    grad_log_target_density = @(x) x ./ max(1 - x.^2, eps_bound);

    for i = 1:num_samples
        % Clamp current_x inside safe domain
        x_c = min(max(current_x, -1 + eps_bound), 1 - eps_bound);

        % Step 1: Sample z ~ N(0, 1)
        z = randn();

        % Step 2: Compute probability p(x, z)
        grad_val = grad_log_target_density(x_c);
        arg_p = sqrt(2*h) * z * grad_val;
        % Prevent overflow in exp via stable sigmoid:
        if arg_p >= 0
            p_xz = 1 / (1 + exp(-arg_p));
        else
            exp_arg = exp(arg_p);
            p_xz = exp_arg / (1 + exp_arg);
        end

        % Step 3: Sample b in {-1,1} with probability p_xz
        b = 1;
        if rand() >= p_xz
            b = -1;
        end

        % Step 4: Proposed move
        proposed_x = current_x + sqrt(2*h) * b * z;

        % Check proposed_x inside smaller domain
        if proposed_x > -1 + eps_bound && proposed_x < 1 - eps_bound
            % Clamp proposed_x for stable evaluation
            x_p = min(max(proposed_x, -1 + eps_bound), 1 - eps_bound);

            grad_val_prop = grad_log_target_density(x_p);

            % Compute log acceptance with numerically stable log1pexp
            term1 = log_target_density(x_p) - log_target_density(x_c);

            term2 = -log1pexp( sqrt(2*h) * b * z * grad_val_prop ) + ...
                    log1pexp( -sqrt(2*h) * b * z * grad_val );

            logaccept = term1 + term2;

            if log(rand()) < logaccept
                current_x = proposed_x;
            end
        end

        samples(i) = current_x;
    end
end
