%% Comparison of RW, MALA, and Skew-Symmetric Proposals at x=-2
clear; clc; close all;

% Define full x-axis range
y_full = linspace(-4,8,1000);

% Fixed reference point
x = -2;

%% Target density pi(x) ∝ exp(-x^4)
pi_unnorm = exp(-y_full.^4);
Z = trapz(y_full, pi_unnorm);     
pi_density = pi_unnorm / Z;

%% Helper functions
phi = @(z) (1/sqrt(2*pi)) * exp(-0.5*z.^2);          
logistic_cdf = @(z) 1 ./ (1 + exp(-z));              
normal_pdf = @(z, mu, sigma) (1/(sqrt(2*pi)*sigma)) * exp(-0.5*((z-mu)/sigma).^2);

%% Gradients
grad_log_pi = 2*x^3;  
h = 0.5;

%% Random Walk proposal: from -4 to 2
y_rw = y_full(y_full <= 2);
rw_density = normal_pdf(y_rw, x, 1);

%% MALA proposal: from 2 to 8
mala_mean = x - h*grad_log_pi; % 6
y_mala = y_full(y_full >= 2 & y_full <= 8);
mala_density = normal_pdf(y_mala, mala_mean, 1);

% Add invisible point at y=8 to ensure axis extends fully
y_mala(end+1) = 8;
mala_density(end+1) = 0;

%% Skew-symmetric proposal
g = 2 * logistic_cdf(-(y_full - x)*4*x^3) .* phi(y_full - x);
Zg = trapz(y_full, g);
g = g / Zg;

%% Plot
figure('Position',[200 200 900 400]); hold on; box on;

plot(y_rw, rw_density, 'b-', 'LineWidth', 1.8);
plot(y_mala, mala_density, 'r--', 'LineWidth', 1.8);
plot(y_full, g, 'm-.', 'LineWidth', 1.8);
plot(y_full, pi_density, 'k-', 'LineWidth', 2);

% Markers
yline(0, 'k-');
plot(x, 0, 'kv', 'MarkerFaceColor', 'k');
plot(mala_mean, 0, 'kv', 'MarkerFaceColor', 'k');

%% Labels below x-axis using absolute coordinates
ax = gca;
max_density = max([rw_density, mala_density, g, pi_density]);

% Move both labels further down
text(x, -0.08*max_density, 'x = -2', ...
    'HorizontalAlignment','center','VerticalAlignment','top','FontSize',11);

text(mala_mean, -0.12*max_density, 'x + h\nabla log \pi(x)', ...
    'HorizontalAlignment','center','VerticalAlignment','top','FontSize',11);

%% Labels and legend
xlabel('');  
ylabel('Density');
legend({'Random Walk proposal', ...
        'MALA proposal', ...
        'Barker proposal', ...
        'Target \pi(x)'}, ...
        'Location', 'north');  % legend on top to avoid overlapping densities

xlim([-4 8]);  % explicitly set x-axis limits
ylim([0 max_density*1.05]); % slightly above max density
set(gca, 'FontSize', 12);
title('Comparison of Random Walk, MALA, and Skew-Symmetric Proposals at x = -2');

%% Adjust plot height so text is visible
outerpos = ax.OuterPosition;
ti = ax.TightInset;
ax.Position = [outerpos(1)+ti(1), outerpos(2)+0.15, outerpos(3)-ti(3), outerpos(4)-ti(4)-0.1];


