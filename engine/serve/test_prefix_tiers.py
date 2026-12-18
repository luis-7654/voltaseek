import os
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from serve.ds_static_first import static_first
from serve.server import deepseek_restore_points, deepseek_restore_points_fast, StrataEngine


class PrefixTiers(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        flags = patch.dict(os.environ, MAYA_DS4_PREFIX_TIERS='1', MAYA_DS4_STATIC_FIRST='1',
                           MAYA_DS4_PREFIX_LEARNING_DIR=tmp.name)
        flags.start()
        self.addCleanup(flags.stop)

    def test_learn_and_pin(self):
        def prompt(value):
            return [dict(role='system', content='Keep order.\n\nBucket: ' + value + '\n\nUse tools.'),
                    dict(role='user', content='hello')]
        a, _ = static_first(prompt('red123'))
        b, _ = static_first(prompt('blue234'))
        self.assertEqual(a[0], b[0])
        self.assertIn('red123', a[1]['content'])
        self.assertIn('blue234', b[2]['content'])
        self.assertNotIn('red123', str(b))
        again, _ = static_first(prompt('red123') + [dict(role='assistant', content='ok')])
        self.assertEqual(again[:-1], a)
        for f in self.root.iterdir():
            self.assertNotIn(b'red123', f.read_bytes())
            self.assertNotIn(b'hello', f.read_bytes())

    def test_roles(self):
        for name in ('Alice', 'Bob'):
            blocks = [dict(type='text', text=t) for t in
                      (f'<system-reminder>{name}</system-reminder>',
                       '<system-reminder>gitStatus: Monday</system-reminder>', 'question')]
            out, _ = static_first([dict(role='system', content='rules'), dict(role='user', content_blocks=blocks)])
            self.assertEqual(out[2]['role'], 'user')
            self.assertIn(name, out[2]['content'])
            self.assertEqual(out[-1]['content_blocks'], blocks[1:])
            self.assertNotIn(name, str([m for m in out if m['role']=='system']))

    def test_boundaries(self):
        for reminder in ([], [2] + [7]*30):
            ids = [1] + [5]*1200 + [1] + [6]*20 + reminder + [1,8,2,9]
            for plan in deepseek_restore_points, deepseek_restore_points_fast:
                pts = plan(ids, 2, 1, tail=0)
                self.assertEqual(pts['core'], 1201)
                self.assertEqual(pts['shared'], len(ids)-4)
                self.assertIn(' core=1201', StrataEngine.restore_keys({'_restore': pts}))

    def test_short_config(self):
        ids = [1] + [5]*1200 + [1,6,1,8,2,9]
        self.assertEqual(deepseek_restore_points(ids, 2, 1)['shared'], 1201)

    def test_unknown_harness(self):
        def sample(n):
            return static_first([dict(role='system', content=(
                f'Instructions stay here.\n\n<orbital>{n}</orbital>\n\n'
                f'Worker [{n}]\n\nFleet = zz\nShard = {n}\n\nPolicy stays here.')),
                dict(role='user', content='hi')])[0]
        a = sample('AA8173')
        b = sample('BB9437')
        c = sample('CC4218')
        self.assertEqual(a[0], b[0])
        self.assertEqual(b[0], c[0])
        self.assertEqual(b[2]['content'].count('BB9437'), 3)
        self.assertEqual(c[2]['content'].count('CC4218'), 3)
        self.assertNotIn('AA8173', str(c))
        self.assertIn('Policy stays here.', c[0]['content'])

    def test_tool_and_config_isolation(self):
        from serve.frontend import ChatTemplate
        template = ChatTemplate(str(Path(__file__).resolve().parents[1] / 'tools/ds4/chat_template.jinja'))
        def render(name):
            return str(template.render([dict(role='system', content='base instructions'),
                                        dict(role='user', content='hello'),
                                        dict(role='system', content='Skills of ' + name)],
                                       tools=[dict(name='mcp__' + name), dict(name='shared_tool')]))
        a, b = render('one'), render('two')
        self.assertIn('mcp__one', a)
        self.assertNotIn('mcp__one', b)
        self.assertNotIn('Skills of one', b)
        self.assertEqual(a.split('<｜System｜>')[1], b.split('<｜System｜>')[1])
        self.assertIn('shared_tool', b.split('<｜System｜>')[1])

    def test_dynamic_before_stable_reminder(self):
        git = '<system-reminder>gitStatus: clean</system-reminder>'
        stable = '<system-reminder>project notes</system-reminder>'
        for value in (git + stable + 'ask', [dict(type='text', text=x) for x in (git, stable, 'ask')]):
            result, _ = static_first([dict(role='system', content='base'), dict(role='user', content=value)])
            self.assertEqual(result[2], dict(role='user', content=stable))
            self.assertIn(git, str(result[-1]))
            self.assertIn('ask', str(result[-1]))
            self.assertNotIn(stable, str(result[-1]))

    def test_historical_dates_do_not_disable_instructions(self):
        doc = '<system-reminder>Instructions:\n' + ('History 12:34 UTC.\n' * 19) + 'rules ' * 9000 + '</system-reminder>'
        def sample(n, answer=False):
            parts = [doc, '<system-reminder>gitStatus: ' + str(n) + '</system-reminder>', str(n)]
            history = [dict(role='system', content='base'),
                       dict(role='user', content_blocks=[dict(type='text', text=p) for p in parts])]
            if answer:
                history.append(dict(role='assistant', content='ok'))
            return static_first(history)[0]
        a, b = sample(1), sample(2)
        self.assertEqual(a[:4], b[:4])
        self.assertEqual(a[2], dict(role='user', content=doc))
        self.assertIn('gitStatus: 2', str(b[-1]))
        self.assertEqual(sample(1, True)[:-1], a)
        self.assertFalse(any(b'History' in f.read_bytes() for f in self.root.iterdir()))

    def test_learn_new_reminder_and_keep_first_turn_pinned(self):
        def sample(value, answer=False):
            reminder = '<system-reminder>OpaqueField: ' + value + '</system-reminder>'
            stable = '<system-reminder>fixed rules</system-reminder>'
            history = [dict(role='system', content='base'), dict(role='user', content=reminder+stable+'ask')]
            if answer:
                history.append(dict(role='assistant', content='ok'))
            return static_first(history)[0]
        a = sample('one')
        b = sample('two')
        self.assertIn('OpaqueField: two', b[-1]['content'])
        self.assertIn('fixed rules', b[2]['content'])
        self.assertNotIn('OpaqueField: one', str(b))
        self.assertEqual(a, sample('one', True)[:-1])
        self.assertEqual(b, sample('two', True)[:-1])

    def test_spare_point_before_version_difference(self):
        for size in (1, 200):
            a = [1] + [4]*6000 + [1] + [6]*size + [1,8,2,9]
            b = a.copy()
            b[1192] = 7
            for plan in deepseek_restore_points, deepseek_restore_points_fast:
                points = plan(a, 2, 1, tail=0)
                self.assertIn(1024, points.values())
                self.assertEqual(points, plan(b, 2, 1, tail=0))
                self.assertEqual(a[:1024], b[:1024])
                self.assertNotEqual(a[:points['shared']], b[:points['shared']])

    def test_prefaced_git_snapshot_stays_late(self):
        git = '<system-reminder>Context follows.\n\ngitStatus: ' + 'x'*900 + '</system-reminder>'
        stable = '<system-reminder>Rules</system-reminder>'
        result, _ = static_first([dict(role='system', content='base'),
                                  dict(role='user', content=git+stable+'ask')])
        self.assertIn(git, result[-1]['content'])
        self.assertEqual(result[2]['content'], stable)
