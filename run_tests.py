import sys, pytest, os
# Ensure src is on path
os.environ['PYTHONPATH'] = '.'
exit_code = pytest.main(['-q'])
sys.exit(exit_code)
