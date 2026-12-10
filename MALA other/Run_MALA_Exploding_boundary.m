
rng(2026);

% --- Parameters ---
h = 0.1;
N = 10000;
x0 = 0.5;

% --- Run MALA ---
[samples, acc_rate] = MALA_Exploding_boundary(h, N, x0);

% --- Traceplot ---
figure;
plot(samples, 'b');
xlabel('Iteration');
ylabel('x');

% --- Histogram + Density Overlay ---
figure;

% Histogram
histogram(samples, 50, 'Normalization', 'pdf', ...
          'FaceColor', [0.2 0.6 1.0], 'EdgeColor', 'none');
hold on;

% Target density: pi(x) ∝ 1 / sqrt(1 - x^2)
x_vals = linspace(-0.999, 0.999, 1000);  % avoid ±1
pi_x = 1 ./ sqrt(1 - x_vals.^2);

% Normalize the density to integrate to 1
pi_x = pi_x / trapz(x_vals, pi_x);

% Plot the normalized target density
plot(x_vals, pi_x, 'r', 'LineWidth', 2);

% Final touches
xlabel('x');
ylabel('Density');
legend('Samples', 'Target Density', 'Location', 'best');
grid on;

% --- Display acceptance rate ---
fprintf('Acceptance rate: %.2f%%\n', 100 * acc_rate);
