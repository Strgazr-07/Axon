import io
import json
import sys
import unittest

loader = unittest.TestLoader()
suite = loader.discover("tests")
stream = io.StringIO()
result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
summary = {
    "tests_run": result.testsRun,
    "failures": len(result.failures),
    "errors": len(result.errors),
    "skipped": len(result.skipped),
    "was_successful": result.wasSuccessful(),
    "output": stream.getvalue(),
}
print(json.dumps(summary))
sys.exit(0 if result.wasSuccessful() else 1)
