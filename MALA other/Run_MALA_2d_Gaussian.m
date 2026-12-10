% run_MALA_analysis.m
% Run MALA (h = 0.35, N = 1e4) and visualize diagnostics

clear; clc; close all;

% Parameters
x0 = [4; 5];
N = 10000;
h = 0.35;

% Run MALA
[samples, avg_accept_prob] = MALA_2d_Gaussian(N, h, x0);
fprintf('Average acceptance probability: %.4f\n', avg_accept_prob);

%% 1. 2D Path Plot (first 1000 steps only)
figure;
plot(samples(1,1:1000), samples(2,1:1000), '-o', ...
    'Color', 'b', 'MarkerSize', 2, 'LineWidth', 0.5);
xlabel('x_1'); ylabel('x_2');
axis equal; grid on;

%% 2. Autocorrelation of x1, blue circles only
x1 = samples(1, :);
max_lag = 50;
acf_vals = autocorr_custom(x1, max_lag);

figure;
plot(0:max_lag, acf_vals, 'bo', 'MarkerSize', 6, 'LineWidth', 1.2);
xlabel('Lag'); ylabel('Autocorrelation');
xlim([0 max_lag]); ylim([-0.1 1]);
grid on;

%% 3. Histogram of x1 with overlaid N(0,1)
figure;
edges = linspace(min(x1)-1, max(x1)+1, 50);
bin_centers = 0.5 * (edges(1:end-1) + edges(2:end));
counts = histcounts(x1, edges, 'Normalization', 'pdf');
bar(bin_centers, counts, 1, 'FaceColor', [0.5 0.5 1], 'EdgeColor', 'none');
hold on;

x_vals = linspace(min(x1)-1, max(x1)+1, 200);
normal_pdf = (1 / sqrt(2*pi)) * exp(-0.5 * x_vals.^2);
plot(x_vals, normal_pdf, 'r', 'LineWidth', 2);

xlabel('x_1'); ylabel('Density');
legend('Samples from first coordinate', 'True marginal N(0,1)');
grid on;

%% 4. Traceplot of x1 (first 1000 samples) + rotated Normal(0,1) density + legend
figure;
% Plot the trace of x1
h_trace = plot(1:1000, samples(1,1:1000), 'b'); % store handle for legend
xlabel('Iteration');
ylabel('x_1');
grid on;
hold on;

% Define y-axis values for the normal PDF
y_vals = linspace(-3, 3, 200);
normal_pdf = (1 / sqrt(2*pi)) * exp(-0.5 * y_vals.^2);

% Horizontal span for the rotated density
x_start = 1020;
x_end = 1200;
x_span = x_end - x_start;

% Scale the PDF horizontally to fit nicely in that space
scaled_pdf = (normal_pdf / max(normal_pdf)) * (x_span * 0.8);
x_coords = x_start + scaled_pdf;

% Plot the rotated density curve
h_density = plot(x_coords, y_vals, 'k', 'LineWidth', 2); % handle for legend

% Set y-axis limits
ylim([-3, 3]);

% Add legend
legend([h_trace, h_density], {'h=0.35', 'Marginal density'}, ...
       'Location', 'southwest');

hold off;




%% --- Custom autocorrelation function ---
function acf = autocorr_custom(x, max_lag)
    x = x(:); % Ensure column
    N = length(x);
    x = x - mean(x);
    var_x = sum(x.^2) / N;
    acf = zeros(max_lag+1, 1);
    for k = 0:max_lag
        acf(k+1) = sum(x(1:N-k) .* x(1+k:N)) / (N - k) / var_x;
    end
end


