import unittest
import importlib.metadata as md
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from solution.install_runtime import make_plan,RUNTIME


class InstallRuntimeTest(unittest.TestCase):
    def test_compatible_torch_and_image_versions_are_kept(self):
        versions={name:pin for name,pin,_,_ in RUNTIME}
        versions.update(torch='2.7.1+cu126',numpy='2.1.0',accelerate='1.10.0',**{'pydantic-core':'2.50.5'})
        kept,install=make_plan(lambda name:versions[name])
        self.assertEqual(kept['torch'],'2.7.1+cu126')
        self.assertEqual(install,[])
        for name in ('datasets','pyarrow','pandas','trl','bitsandbytes'):
            self.assertNotIn(name,versions)

    def test_minimum_retained_versions_satisfy_pinned_linux_runtime_metadata(self):
        lowest={canonicalize_name(name):lower for name,pin,lower,upper in RUNTIME}
        lowest['torch']='2.6.0'
        for name,pin,_,_ in RUNTIME:
            # The local tested environment contains these fallback wheels.
            self.assertEqual(md.version(name),pin,name)
            for raw in md.requires(name) or []:
                requirement=Requirement(raw)
                if requirement.marker and not requirement.marker.evaluate(dict(extra='',
                    platform_system='Linux',sys_platform='linux',python_version='3.11',platform_machine='x86_64')): continue
                key=canonicalize_name(requirement.name)
                if key=='pydantic-core': continue  # ABI exact pin handled by make_plan
                self.assertIn(key,lowest,(name,raw))
                self.assertIn(lowest[key],requirement.specifier,(name,raw,lowest[key]))


if __name__=='__main__': unittest.main()
