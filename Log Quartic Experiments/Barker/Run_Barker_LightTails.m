% Barker Traceplot with Rotated Target Density scaled to x=1500
clear; clc;
rng(2026);

% Parameters
N = 1000;
x0 = 4;
step_sizes = [0.1, 0.01, 0.001, 0.0001];
colors = {'m', 'b', 'g', 'r'};
labels = {'h = 0.1', 'h = 0.01', 'h = 0.001', 'h = 0.0001'};

% Preallocate
samples_all = zeros(N, length(step_sizes));

% Run Barker MCMC for each step-size
for i = 1:length(step_sizes)
    h = step_sizes(i);
    samples_all(:, i) = Barker_mcmc(N, x0, h);
end

% Create traceplot
figure;
hold on;

% Plot each trace
for i = 1:length(step_sizes)
    plot(1:N, samples_all(:, i), 'Color', colors{i}, 'DisplayName', labels{i});
end

% Plot rotated target density on the right
x_vals = linspace(-4, 4, 500);
pi_x = exp(-x_vals.^4);
pi_x = pi_x / trapz(x_vals, pi_x);  % normalize

% Scale density to end at x = 1500
target_max_x = 1500;
pi_x_scaled = (target_max_x - N) * pi_x / max(pi_x);  % stretch from N to 1500
x_density = N + pi_x_scaled;

% Plot rotated density in black
plot(x_density, x_vals, 'k', 'LineWidth', 1.5, 'DisplayName', 'Target $\pi(x)$');

% Labels and legend
xlabel('Iteration');
ylabel('x');
legend('Location', 'southwest', 'Interpreter', 'latex');
xlim([0, 1500]);  % extend x-axis to fit density

hold off;
