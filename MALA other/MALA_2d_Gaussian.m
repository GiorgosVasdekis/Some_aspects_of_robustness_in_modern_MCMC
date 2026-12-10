function [samples, avg_accept_prob] = MALA_2d_Gaussian(numIter, h, x0)
% MALA_2d_Gaussian - MALA sampler for 2D correlated Gaussian
% Inputs:
%   numIter - number of MCMC steps
%   h       - step size
%   x0      - 2x1 column vector (initial point)
% Outputs:
%   samples         - 2 x numIter matrix of samples
%   avg_accept_prob - average acceptance probability

% Target: bivariate Gaussian N(0, Sigma)
mu = [0; 0];
Sigma = [1, 0.8; 0.8, 1];
invSigma = inv(Sigma);

% Initialize
samples = zeros(2, numIter);
x = x0;
sqrt_2h = sqrt(2 * h);
accept_count = 0;

for i = 1:numIter
    grad_log_pi = -invSigma * (x - mu);
    proposal = x + h * grad_log_pi + sqrt_2h * randn(2, 1);
    
    % Log-posterior at current and proposal
    log_pi_x = -0.5 * (x - mu)' * invSigma * (x - mu);
    log_pi_prop = -0.5 * (proposal - mu)' * invSigma * (proposal - mu);
    
    % Proposal densities (Langevin asymmetry)
    grad_log_pi_prop = -invSigma * (proposal - mu);
    forward_diff = proposal - x - h * grad_log_pi;
    backward_diff = x - proposal - h * grad_log_pi_prop;
    q_forward = -0.25 / h * (forward_diff' * forward_diff);
    q_backward = -0.25 / h * (backward_diff' * backward_diff);
    
    log_alpha = log_pi_prop + q_backward - log_pi_x - q_forward;
    
    if log(rand) < log_alpha
        x = proposal;
        accept_count = accept_count + 1;
    end
    
    samples(:, i) = x;
end

avg_accept_prob = accept_count / numIter;
end


