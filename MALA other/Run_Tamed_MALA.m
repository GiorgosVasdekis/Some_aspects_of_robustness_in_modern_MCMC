% Run_Tamed_MALA
clear; clc;

% Settings
n_steps = 1000;            % Number of iterations
x0 = 4;                    % Starting point
h_values = [0.1, 0.01, 0.001, 0.0001];
a_values = [1.0, 0.5];
colors = {'m', 'b', 'g', 'r'};  % Magenta, Blue, Green, Red
legend_labels = {'h=0.1', 'h=0.01', 'h=0.001', 'h=0.0001'};

% Precompute target density π(x)
x_vals = linspace(-4, 4, 1000);
pi_vals = exp(-x_vals.^4);
pi_vals = pi_vals / trapz(x_vals, pi_vals);  % Normalize

% Define where rotated π(x) will be plotted horizontally
x_pi_min = n_steps + 20;     % Just after the trace ends
x_pi_max = 1500;             % End of density plot
pi_scaled = x_pi_min + (x_pi_max - x_pi_min) * (pi_vals / max(pi_vals));

for a_idx = 1:length(a_values)
    a = a_values(a_idx);

    figure; hold on;
    % title removed
    xlabel('Iteration'); ylabel('x');

    % Plot traces for each h
    for h_idx = 1:length(h_values)
        h = h_values(h_idx);
        color = colors{h_idx};

        % Run the sampler
        [samples, ~] = tamed_langevin_mh_1d(h, a, n_steps, x0);

        % Plot trace
        plot(1:n_steps, samples, 'Color', color, 'DisplayName', legend_labels{h_idx});
    end

    % Plot rotated π(x) on the right
    plot(pi_scaled, x_vals, 'k', 'LineWidth', 2, 'DisplayName', '\pi(x)');

    % Axes limits
    xlim([0, x_pi_max + 50]);
    ylim([-5, 5]);

    % Add legend inside axis
    legend('Location', 'southwest');
end

