import unittest


class TaskPaths(unittest.TestCase):
    def test_paths_use_only_the_unprivileged_workspace(self):
        from terminal_env import InvalidTask, checked_path
        self.assertEqual(checked_path('/home/user/results/out.csv'), '/home/user/results/out.csv')
        for path in ['/etc/passwd', '/home/user/../private', '/home/user', '/home/user//x', 'out.csv']:
            with self.assertRaises(InvalidTask):
                checked_path(path)

    def test_every_attempt_requires_independent_final_outputs(self):
        from terminal_env import InvalidTask, validate_task
        task = {'task_id': 'struct', 'fixtures': {'/home/user/x': 'input'}, 'input_paths': ['/home/user/x'], 'output_paths': ['/home/user/x'], 'test_initial_state': 'assert True', 'test_final_state': 'assert True'}
        with self.assertRaises(InvalidTask):
            validate_task(task)


if __name__ == '__main__':
    unittest.main()
