# pylint: disable=line-too-long
import time
import argparse
import numpy as np

from synthetic_sim import ChargedParticlesSim, SpringSim


parser = argparse.ArgumentParser()
parser.add_argument('--simulation', type=str, default='charged',
                    help='What simulation to generate.')
parser.add_argument('--num-train', type=int, default=10000,
                    help='Number of training simulations to generate.')
parser.add_argument('--num-valid', type=int, default=2000,
                    help='Number of validation simulations to generate.')
parser.add_argument('--num-test', type=int, default=2000,
                    help='Number of test simulations to generate.')
parser.add_argument('--length', type=int, default=5000,
                    help='Length of trajectory.')
parser.add_argument('--length_test', type=int, default=5000,
                    help='Length of test set trajectory.')
parser.add_argument('--sample-freq', type=int, default=100,
                    help='How often to sample the trajectory.')
parser.add_argument('--n_balls', type=int, default=5,
                    help='Number of balls in the simulation.')
parser.add_argument('--seed', type=int, default=42,
                    help='Random seed.')
parser.add_argument('--initial_vel', type=int, default=1,
                    help='consider initial velocity')
parser.add_argument('--sufix', type=str, default="",
                    help='add a sufix to the name')
args = parser.parse_args()


initial_vel_norm = 0.5
if not args.initial_vel:
    initial_vel_norm = 1e-16

if args.simulation == 'springs':
    sim = SpringSim(noise_var=0.0, n_balls=args.n_balls)
    suffix = '_springs'
elif args.simulation == 'charged':
    sim = ChargedParticlesSim(noise_var=0.0, n_balls=args.n_balls, vel_norm=initial_vel_norm)
    suffix = '_charged'
else:
    raise ValueError(f'Simulation {args.simulation} not implemented')

suffix += str(args.n_balls) + f"_initvel{args.initial_vel}" + args.sufix
np.random.seed(args.seed)

print(suffix)


def generate_dataset(num_sims, length, sample_freq):
    loc_all = []
    vel_all = []
    edges_all = []
    charges_all = []
    for i in range(num_sims):
        t = time.time()
        trajectory = sim.sample_trajectory(T=length, sample_freq=sample_freq)
        if args.simulation == 'charged':
            loc, vel, edges, charges = trajectory
            charges_all.append(charges)
        else:
            loc, vel, edges = trajectory
        if i % 100 == 0:
            print(f"Iter: {i}, Simulation time: {time.time() - t}")
        loc_all.append(loc)
        vel_all.append(vel)
        edges_all.append(edges)
    charges_all = np.stack(charges_all) if charges_all else None
    loc_all = np.stack(loc_all)
    vel_all = np.stack(vel_all)
    edges_all = np.stack(edges_all)
    return loc_all, vel_all, edges_all, charges_all


if __name__ == "__main__":

    print(f"Generating {args.num_train} training simulations")
    loc_train, vel_train, edges_train, charges_train = generate_dataset(
        args.num_train, args.length, args.sample_freq)

    print(f"Generating {args.num_valid} validation simulations")
    loc_valid, vel_valid, edges_valid, charges_valid = generate_dataset(
        args.num_valid, args.length, args.sample_freq)

    print(f"Generating {args.num_test} test simulations")
    loc_test, vel_test, edges_test, charges_test = generate_dataset(
        args.num_test, args.length_test, args.sample_freq)

    for split, loc, vel, edges, charges in (
        ('train', loc_train, vel_train, edges_train, charges_train),
        ('valid', loc_valid, vel_valid, edges_valid, charges_valid),
        ('test', loc_test, vel_test, edges_test, charges_test),
    ):
        np.save('loc_' + split + suffix + '.npy', loc)
        np.save('vel_' + split + suffix + '.npy', vel)
        np.save('edges_' + split + suffix + '.npy', edges)
        if charges is not None:
            np.save('charges_' + split + suffix + '.npy', charges)
