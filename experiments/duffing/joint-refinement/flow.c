#include <math.h>
#include <stddef.h>

/* Evolve x, v and the Jacobian of (x,v) with respect to (x0,v0,gamma). */
static void field(const double *state, double gamma, double force, double *rate) {
    double x = state[0], v = state[1];
    rate[0] = v;
    rate[1] = x - x*x*x - gamma*v + force;
    for (int j = 0; j < 3; ++j) {
        rate[2+j] = state[5+j];
        rate[5+j] = (1 - 3*x*x)*state[2+j] - gamma*state[5+j] - (j == 2 ? v : 0);
    }
}

void solve(size_t n, int ticks, int direction, const double *initial,
           const double *context, double *positions, double *jacobians) {
    for (size_t i = 0; i < n; ++i) {
        double gamma = initial[3*i+2];
        double state[8] = {initial[3*i], initial[3*i+1], 1, 0, 0, 0, 1, 0};
        double phase = context[3*i], drive = context[3*i+1], omega = context[3*i+2];
        double angle = direction * 0.0981747704246810387;
        double h = angle / omega;
        for (int tick = 0; tick < ticks; ++tick) {
            for (int s = 0; s < 4; ++s) {
                double k1[8], k2[8], k3[8], k4[8], work[8];
                double mid = drive*cos(phase+angle/2);
                field(state, gamma, drive*cos(phase), k1);
                for (int j = 0; j < 8; ++j) work[j] = state[j] + h*k1[j]/2;
                field(work, gamma, mid, k2);
                for (int j = 0; j < 8; ++j) work[j] = state[j] + h*k2[j]/2;
                field(work, gamma, mid, k3);
                for (int j = 0; j < 8; ++j) work[j] = state[j] + h*k3[j];
                phase += angle;
                field(work, gamma, drive*cos(phase), k4);
                for (int j = 0; j < 8; ++j)
                    state[j] += h/6*(k1[j]+2*k2[j]+2*k3[j]+k4[j]);
            }
            size_t index = i*ticks+tick;
            positions[index] = state[0];
            for (int j = 0; j < 3; ++j) jacobians[3*index+j] = state[2+j];
        }
    }
}
