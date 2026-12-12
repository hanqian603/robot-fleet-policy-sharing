import unittest

from adapt_output_layer import blend_output_channels


class OutputChannelTest(unittest.TestCase):
    def test_next_variant_restores_all_other_output_rows(self):
        import torch

        layer, teacher, student = [torch.nn.Linear(2, 7) for _ in range(3)]
        with torch.no_grad():
            teacher.weight.zero_()
            teacher.bias.zero_()
            student.weight.fill_(1.)
            student.bias.fill_(1.)
        blend_output_channels(layer, teacher, student, .45, slice(0, 3))
        self.assertTrue(torch.equal(layer.weight[:, 0], torch.tensor([.45] * 3 + [0.] * 4)))
        blend_output_channels(layer, teacher, student, .45, slice(3, 7))
        self.assertTrue(torch.equal(layer.weight[:, 0], torch.tensor([0.] * 3 + [.45] * 4)))
        self.assertTrue(torch.equal(layer.weight[:, 0], layer.bias))


if __name__ == "__main__":
    unittest.main()
