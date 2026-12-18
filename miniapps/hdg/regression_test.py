#!/usr/bin/env python

# This is the regression testing script for (p)convdiff
# The reference cases are stored in the regress_test(_par) folder

import os
import sys
import subprocess

class bcolors:
	HEADER = '\033[95m'
	OKGREEN = '\033[92m'
	FAIL = '\033[91m'
	WARN = '\033[93m'
	RESET = '\033[0m'

tol = 1e-4
def equal(a, b):
	return abs(a - b) / (abs(a) + abs(b)) < tol

parallel = False
rebase = False
rebase_all = False
filenames = []
argi = 1
while argi < len(sys.argv):
	if sys.argv[argi] == '-par':
		parallel = True
	elif sys.argv[argi] == '-rebase':
		rebase = True
	elif sys.argv[argi] == '-y':
		rebase_all = True
	else:
		break
	argi += 1
filenames = sys.argv[argi:]

if rebase and rebase_all:
	# Ask the user whether to overwrite all reference files with the new outputs
	try:
		answer = input(f"{bcolors.HEADER}REBASE:{bcolors.RESET} overwrite all non-matching files? [y/N] ")
	except EOFError:
		answer = ''
	answer = answer.strip().lower()
	if answer in ('y', 'yes'):
		print(f"{bcolors.WARN}WARNING:{bcolors.RESET} rebasing all non-matching tests!")
	else:
		print(f"Keeping the reference files")
		rebase_all = False

def perform_rebase(filename, output):
	with open(filename, "w") as f:
		f.write(output + '\n')
	print(f"{bcolors.OKGREEN}REBASED:{bcolors.RESET} {filename}")

def confirm_rebase(filename, output):
	if rebase_all:
		perform_rebase(filename, output)
		return True

	# Ask the user whether to overwrite the reference file with the new output
	while True:
		try:
			answer = input(f"{bcolors.HEADER}REBASE:{bcolors.RESET} overwrite {filename}? [y/N] ")
		except EOFError:
			answer = ''
		answer = answer.strip().lower()
		if answer in ('y', 'yes'):
			perform_rebase(filename, output)
			return True
		if answer in ('', 'n', 'no'):
			print(f"Keeping the reference {filename}")
			return False

if parallel:
	path = 'regress_test_par/'
else:
	path = 'regress_test/'

if len(filenames) == 0:
	filenames = os.listdir(path)
	filenames = [ path + name for name in filenames ]

failed = 0
skipped = 0
rebased = 0

print('Running Regression Testing:')

for i, filename in enumerate(filenames):
	# Parsing reference file

	print("----------------------------------------------------------------")
	print(f"Case {i+1}/{len(filenames)}: {filename}")

	if not os.path.isfile(filename):
		failed += 1
		print(f"{bcolors.WARN}NOT FOUND{bcolors.RESET}")
		continue

	def get_ref_option(file, option):
		ref_out = subprocess.getoutput("grep '^   "+option+"$' "+file)
		return len(ref_out) > 0

	dg = get_ref_option(filename, '--discontinuous')
	bcn = get_ref_option(filename, '--bc-neumann')
	rd = get_ref_option(filename, '--reduction')
	hb = get_ref_option(filename, '--hybridization')
	trh1 = get_ref_option(filename, '--trace-H1')
	trbc = get_ref_option(filename, '--trace-ess-bc')
	pa = get_ref_option(filename, '--partial-assembly')
	upwind = get_ref_option(filename, '--upwinded')
	nonlin = get_ref_option(filename, '--nonlinear')
	nonlin_flux = get_ref_option(filename, '--nonlinear-flux')
	nonlin_pot = get_ref_option(filename, '--nonlinear-pot')
	nonlin_conv = get_ref_option(filename, '--nonlinear-convection')
	nonlin_diff = get_ref_option(filename, '--nonlinear-diffusion')

	def get_ref_param(file, param, default=""):
		ref_out = subprocess.getoutput("grep '^   "+param+"' "+file+" | cut -d ' ' -f 5")
		if len(ref_out) > 0:
			return ref_out.split()[0]
		else:
			return default

	problem = int(get_ref_param(filename, '--problem'))
	order = int(get_ref_param(filename, '--order'))
	nx = int(get_ref_param(filename, '--ncells-x'))
	ny = int(get_ref_param(filename, '--ncells-y'))
	mesh = str(get_ref_param(filename, '--mesh'))
	if parallel:
		ref = int(get_ref_param(filename, "--serial-ref-levels", "-1"))
	else:
		ref = int(get_ref_param(filename, "--ref-levels", "-1"))
	kappa = float(get_ref_param(filename, '--kappa', "1"))
	hdg = int(get_ref_param(filename, '--hdg_scheme', "1"))
	nls = int(get_ref_param(filename, '--nonlinear-solver', "0"))

	file = open(filename, "r")
	ref_out = file.readlines()
	ref_L2_t_idx = ref_out[-1].find('= ')
	ref_L2_q_idx = ref_out[-2].find('= ')
	ref_L2_t = float(ref_out[-1][ref_L2_t_idx+2::])
	ref_L2_q = float(ref_out[-2][ref_L2_q_idx+2::])
	ref_solver_idx = ref_out[-4].find(' ')
	ref_solver = ref_out[-4][:ref_solver_idx]
	ref_iters_idx_a = ref_out[-4].find('converged in')
	ref_iters_idx_b = ref_out[-4].find(' iterations')
	ref_iters = int(ref_out[-4][ref_iters_idx_a+13:ref_iters_idx_b])

	# Construct the command line
	if parallel:
		command_line = "mpirun -np 2 ./pconvdiff -no-vis"
	else:
		command_line = "./convdiff -no-vis"

	if nx > 0:
		command_line += f" -nx {nx}"
		command_line += f" -ny {ny}"
	else:
		command_line += f" -m {mesh}"
		if parallel:
			command_line += f" -rs {ref}"
		else:
			command_line += f" -r {ref}"
	command_line += f" -p {problem}"
	command_line += f" -o {order}"
	if dg:
		command_line += ' -dg'
	if bcn:
		command_line += ' -bcn'
	if rd:
		command_line += ' -rd'
	if hb:
		command_line += ' -hb'
		if trh1:
			command_line += ' -trh1'
		if trbc:
			command_line += ' -trbc'
	if pa:
		command_line += ' -pa'
	if upwind:
		command_line += ' -up'
	if nonlin:
		command_line += ' -nl'
	if nonlin_flux:
		command_line += ' -nlu'
	if nonlin_pot:
		command_line += ' -nlp'
	if nonlin_conv:
		command_line += ' -nlc'
	if nonlin_diff:
		command_line += ' -nld'
	if kappa != 1.:
		command_line += f' -k {kappa}'
	if hdg != 1:
		command_line += f' -hdg {hdg}'
	if nls != 0 and (nonlin or nonlin_flux or nonlin_pot or nonlin_diff):
		command_line += f' -nls {nls}'

	print(f"RUNNING: {command_line}", end='\r', flush=True)

	# Run test case
	cmd_out = subprocess.getoutput(command_line)
	split_cmd_out = cmd_out.splitlines()

	# Process the result
	fail = False
	try:
		test_L2_t_idx = split_cmd_out[-1].find('= ')
		test_L2_q_idx = split_cmd_out[-2].find('= ')
		test_L2_t = float(split_cmd_out[-1][test_L2_t_idx+2::])
		test_L2_q = float(split_cmd_out[-2][test_L2_q_idx+2::])
		test_solver_idx = split_cmd_out[-4].find(' ')
		test_solver = split_cmd_out[-4][:test_solver_idx]
		test_iters_idx_a = split_cmd_out[-4].find('converged in ')
		test_iters_idx_b = split_cmd_out[-4].find(' iterations')
		test_iters = int(split_cmd_out[-4][test_iters_idx_a+13:test_iters_idx_b])
	except:
		fail = True

	if not fail:
		if test_solver == ref_solver and test_iters == ref_iters:
			if equal(ref_L2_t, test_L2_t) and equal(ref_L2_q, test_L2_q):
				print(f"{bcolors.OKGREEN}SUCCESS:{bcolors.RESET} {command_line}", flush=True)
			else:
				fail = True
		elif test_solver != ref_solver:
			print(f"{bcolors.HEADER}SKIPPING:{bcolors.RESET} {command_line} → incompatible preconditioner")
			skipped += 1
		else:
			print(f"{bcolors.WARN}DIFFERS:{bcolors.RESET} {command_line} → different number of iterations")
			print(cmd_out)
			if rebase and confirm_rebase(filename, cmd_out):
				rebased += 1
			else:
				failed += 1

	if fail:
		print(f"{bcolors.FAIL}FAILING:{bcolors.RESET} {command_line}", flush=True)
		print(cmd_out)
		if rebase and confirm_rebase(filename, cmd_out):
			rebased += 1
		else:
			failed += 1

print("----------------------------------------------------------------")
if skipped > 0:
	skipped_str = f" ({skipped} / {len(filenames)} skipped)"
else:
	skipped_str = ""
if rebased > 0:
	skipped_str += f" ({rebased} / {len(filenames)} rebased)"
if failed == 0:
	print(f"{bcolors.OKGREEN}SUCCESS:{bcolors.RESET} all tests finished succesfully!" + skipped_str)
else:
	print(f"{bcolors.FAIL}FAIL:{bcolors.RESET} {failed} / {len(filenames)} tests failed!" + skipped_str)
