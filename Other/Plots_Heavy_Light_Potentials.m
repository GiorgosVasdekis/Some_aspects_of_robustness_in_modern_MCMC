% ============================================================
% Plot 1: Negative log-densities of Laplace, Normal, Log-Quartic
% ============================================================

x = linspace(-4, 4, 1000);

% Define -log densities (up to constant)
U_laplace = abs(x);           % Laplace(0,1)
U_normal  = 0.5 * x.^2;       % Standard Normal
U_logquartic = x.^4;          % Log-Quartic

% Plot
figure;
plot(x, U_laplace, 'r-', 'LineWidth', 1.5); hold on;
plot(x, U_normal, 'b-', 'LineWidth', 1.5);
plot(x, U_logquartic, 'g-', 'LineWidth', 1.5);

xlabel('x');
ylabel('-log density (up to const)');
legend('Laplace(0,1)', 'Standard Normal', 'Log-Quartic', 'Location', 'NorthWest');
grid on;

% Save the first figure
saveas(gcf, 'neglog_plot1.png');   % You can also use .fig, .pdf, etc.


% ============================================================
% Plot 2: Negative log-densities of Laplace, exp(-|x|^{0.5}), and Cauchy
% ============================================================

x = linspace(-6, 6, 2000);

% Define -log densities (up to constant)
U_laplace = abs(x);          % Laplace(0,1)
U_halfpow = abs(x).^0.5;     % exp(-|x|^{0.5})
U_cauchy  = log(1 + x.^2);   % Cauchy(0,1)

% Plot
figure;
plot(x, U_laplace, 'r-', 'LineWidth', 1.5); hold on;
plot(x, U_halfpow, 'b-', 'LineWidth', 1.5);
plot(x, U_cauchy, 'g-', 'LineWidth', 1.5);

xlabel('x');
ylabel('-log density (up to const)');
legend('Laplace(0,1)', 'exp(-|x|^{0.5})', 'Cauchy(0,1)', 'Location', 'North');
grid on;

% Save the second figure
saveas(gcf, 'neglog_plot2.png');

