%% MALA for high-dimensional truncated Gaussian target
% Target: product of 10^4 i.i.d. N(0,1) truncated to [-1,1]
clear; clc;

% --- Parameters ---
d = 10000;           % Dimension
N = 1e6;             % Number of iterations
h = 0.0000005;            % Step size (now for drift term directly)
x_curr = 0.5 * ones(d, 1);  % Initial position
samples = zeros(1, N);      % Store one coordinate
accept_count = 0;

fprintf('Running MALA (drift=h∇logπ, noise=√(2h)N(0,1)) for %dD truncated Gaussian...\n', d);

% --- Gradient of log target (for Gaussian part) ---
grad_log_pi = @(x) -x;   % ∇log π(x) = -x, for untruncated Gaussian

for n = 1:N
    % --- Proposal mean ---
    mu = x_curr + h * grad_log_pi(x_curr);

    % --- Proposal step ---
    x_prop = mu + sqrt(2*h) * randn(d,1);

    % --- Reject if outside [-1,1]^d ---
    if any(abs(x_prop) > 1)
        samples(n) = x_curr(1);
        continue;
    end

    % --- Log target (unnormalized Gaussian inside support) ---
    log_pi_curr = -0.5 * sum(x_curr.^2);
    log_pi_prop = -0.5 * sum(x_prop.^2);

    % --- Asymmetric Gaussian proposals ---
    q_fwd = -norm(x_prop - x_curr - h*grad_log_pi(x_curr))^2 / (4*h);
    q_bwd = -norm(x_curr - x_prop - h*grad_log_pi(x_prop))^2 / (4*h);

    % --- MH acceptance ---
    log_alpha = log_pi_prop - log_pi_curr + q_bwd - q_fwd;

    if log(rand) < log_alpha
        x_curr = x_prop;
        accept_count = accept_count + 1;
    end

    samples(n) = x_curr(1);
end

% --- Acceptance rate ---
accept_rate = accept_count / N;
fprintf('Average acceptance rate: %.3f\n', accept_rate);

%% --- Diagnostics ---
% Trace plot
figure;
plot(samples, 'LineWidth', 1);
xlabel('Iteration');
ylabel('x_1');
grid on;

% Histogram vs target (truncated Gaussian)
figure;
histogram(samples, 50, 'Normalization', 'pdf', 'FaceColor', 'b', 'EdgeColor', 'none');
hold on;

% Target 1D truncated Gaussian density (unnormalized)
fplot(@(x) exp(-0.5*x.^2) .* (abs(x)<=1), [-1.2 1.2], 'r', 'LineWidth', 2);
xlabel('x_1');
ylabel('Density');
legend('Samples', 'Target');
grid on;
