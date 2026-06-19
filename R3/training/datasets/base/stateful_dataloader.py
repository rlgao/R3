import torch


class StatefulDataLoader(torch.utils.data.DataLoader):
    def _stateful_component(self):
        """Return the sampler-like object that owns resume state."""
        batch_sampler = getattr(self, "batch_sampler", None)
        if hasattr(batch_sampler, "state_dict") and hasattr(batch_sampler, "load_state_dict"):
            return "batch_sampler", batch_sampler

        sampler = getattr(self, "sampler", None)
        if hasattr(sampler, "state_dict") and hasattr(sampler, "load_state_dict"):
            return "sampler", sampler

        return None, None

    def state_dict(self):
        """Return loader state so Lightning can resume mid-epoch."""
        key, component = self._stateful_component()
        if component is None:
            return {}
        return {key: component.state_dict()}

    def load_state_dict(self, state_dict):
        """Restore loader state before Lightning recreates the iterator."""
        if not state_dict:
            return

        key, component = self._stateful_component()
        if key is None or component is None:
            raise ValueError("Received dataloader resume state, but the current loader is not stateful.")
        if key not in state_dict:
            raise ValueError(f"Missing '{key}' in dataloader state: found keys {list(state_dict.keys())}")

        component_state = state_dict[key]
        component.load_state_dict(component_state)

        epoch = component_state.get("epoch") if isinstance(component_state, dict) else None
        if epoch is not None and hasattr(self.dataset, "set_epoch"):
            self.dataset.set_epoch(epoch)