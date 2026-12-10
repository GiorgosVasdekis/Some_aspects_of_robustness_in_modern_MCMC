%% Traceplot of x1 with Rotated True Marginal Density (Truncated Normal)
clear; clc;

% Parameters
N = 1000;
h = 0.25;
x0 = [0.3; 0.7];

% Run MALA (make sure MALA_2d_truncated.m exists)
[samples, accept_rate] = MALA_2d_truncated(N, h, x0);
fprintf('Acceptance rate: %.2f%%\n', accept_rate);

x1_trace = samples(:,1);

% Define truncated normal density (mean 0, variance 2), base MATLAB
norm_pdf_0_sqrt2 = @(x) (1 / sqrt(4*pi)) * exp(-x.^2 / 4);
norm_cdf_0_sqrt2 = @(x) 0.5 * (1 + erf(x / 2));
Z = norm_cdf_0_sqrt2(1) - norm_cdf_0_sqrt2(-1);
pdf_trunc = @(x) norm_pdf_0_sqrt2(x) / Z;

x_vals = linspace(-1, 1, 300);
pdf_vals = pdf_trunc(x_vals);

%% === Figure 1: Traceplot with Rotated Target Density ===
figure;
hold on;

% Plot trace of x1
plot(1:N, x1_trace, 'b', 'LineWidth', 1.2);
xlabel('Iteration');
ylabel('x_1');
box on;

% Get current axis limits
ax = gca;
ylims = ax.YLim;

% Scale and shift density so it ends at x ≈ 1200
density_end = 1200;
scale_factor = N * 0.8;
scaled_pdf = pdf_vals * scale_factor;
x_shift = density_end - max(scaled_pdf);

% Plot rotated density in black
plot(scaled_pdf + x_shift, x_vals, 'k', 'LineWidth', 2, 'DisplayName', 'Target \pi(x)');

% Final plot limits
xlim([0, density_end + 50]);
ylim(ylims);


%% === Figure 2: Histogram of x1 with Target Density Overlay ===
figure;

% Plot histogram of x1
histogram(x1_trace, 30, 'Normalization', 'pdf', 'FaceColor', [0.6 0.8 1], 'EdgeColor', 'none');
hold on;

% Plot true truncated density in red
plot(x_vals, pdf_vals, 'r-', 'LineWidth', 2);

xlabel('x_1');
ylabel('Density');
legend('Samples', 'True Density', 'Location', 'best');
xlim([-1, 1]);
box on;


