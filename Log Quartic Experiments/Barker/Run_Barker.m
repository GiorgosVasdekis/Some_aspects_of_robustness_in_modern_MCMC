% --- Run Barker MCMC and plot trace + histogram with true density ---

% Parameters
N = 1000;           % Number of iterations
h = 0.1;            % Step size
x0 = 0.5;           % Initial point (in (-1, 1))

% Run Barker MCMC (make sure function Barker_mcmc is in your path)
samples = Stable_Barker_mcmc(N, x0, h);

% --- Traceplot ---
figure;
plot(samples, 'b');
xlabel('Iteration');
ylabel('x');

% --- Histogram with true density ---
figure;
histogram(samples, 40, 'Normalization', 'pdf', 'FaceColor', [0.2, 0.6, 1]); hold on;

% Overlay the true density
x_vals = linspace(-0.999, 0.999, 1000);  % Avoid singularities at ±1
true_density = 1 ./ (pi * sqrt(1 - x_vals.^2));
plot(x_vals, true_density, 'r', 'LineWidth', 2);

xlabel('x');
ylabel('Density');
legend('Samples', 'Target Density', 'Location', 'best');
grid on;

